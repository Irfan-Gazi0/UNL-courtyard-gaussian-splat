"""Make per-photo priors for training: aligned monocular depth and semantic masks.

For every photo in COLMAP_DIR/images (poses in COLMAP_DIR/sparse/0, text format):
  - Depth Anything V2 predicts relative inverse depth (disparity). It is fitted per photo
    to the COLMAP sparse points seen in that photo (inv_depth = a * disparity + b, robust
    least squares, sky pixels excluded), so the result is in scene units.
    Saved as float16 inverse depth, at 1/REDUCE resolution: OUT/depth/<name>.npy
    (0 where invalid). Fit stats go to OUT/depth_fit.json.
  - SegFormer (ADE20K) labels each pixel. Saved as uint8 PNG at the same resolution:
    OUT/masks/<name>.png with 0 = scene, 1 = sky, 2 = transient (people and other movers).

Usage: python prep_priors.py COLMAP_DIR OUT_DIR [--reduce 2]
"""
import argparse
import json
import os
import threading
import queue

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

ADE_SKY = 2
# person, bicycle(127), minibike/motorbike(116), animal(126), bus(80), truck(83), van(102)
# Parked vehicles are static, so cars (20) are kept as scene.
ADE_TRANSIENT = [12, 127, 116, 126]


def read_points3d(path):
    ids, xyz = [], []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split(maxsplit=4)
        ids.append(int(p[0]))
        xyz.append((float(p[1]), float(p[2]), float(p[3])))
    ids = np.array(ids)
    xyz = np.array(xyz)
    lut = np.full(ids.max() + 1, -1, np.int64)
    lut[ids] = np.arange(len(ids))
    return lut, xyz


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_images_with_points(path):
    out = []
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                break
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            R = qvec2rotmat([float(v) for v in p[1:5]])
            t = np.array([float(v) for v in p[5:8]])
            pts = np.array(f.readline().split(), dtype=np.float64).reshape(-1, 3)
            pts = pts[pts[:, 2] >= 0]
            out.append(dict(name=" ".join(p[9:]), R=R, t=t, uv=pts[:, :2], pid=pts[:, 2].astype(np.int64)))
    return out


def robust_affine(x, y, iters=4):
    """Fit y = a x + b, dropping outliers by MAD each round. Returns a, b, inlier fraction."""
    keep = np.ones(len(x), bool)
    a, b = 1.0, 0.0
    for _ in range(iters):
        A = np.stack([x[keep], np.ones(keep.sum())], 1)
        a, b = np.linalg.lstsq(A, y[keep], rcond=None)[0]
        r = np.abs(a * x + b - y)
        mad = np.median(r[keep]) + 1e-12
        keep = r < 3.0 * 1.4826 * mad
        if keep.sum() < 20:
            break
    return float(a), float(b), float(keep.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("colmap")
    ap.add_argument("out")
    ap.add_argument("--reduce", type=int, default=2)
    ap.add_argument("--depth-model", default="depth-anything/Depth-Anything-V2-Large-hf")
    ap.add_argument("--seg-model", default="nvidia/segformer-b5-finetuned-ade-640-640")
    ap.add_argument("--plane", default=None, help="plane.npy (up vector first); photos are turned upright for the models")
    ap.add_argument("--depth-size", type=int, default=770, help="long side fed to the depth model (multiple of 14)")
    a = ap.parse_args()

    from transformers import AutoModelForDepthEstimation, SegformerForSemanticSegmentation

    os.makedirs(os.path.join(a.out, "depth"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    sp = os.path.join(a.colmap, "sparse", "0")
    print("reading COLMAP model...", flush=True)
    lut, P3 = read_points3d(os.path.join(sp, "points3D.txt"))
    ims = read_images_with_points(os.path.join(sp, "images.txt"))
    print(f"{len(ims)} images, {len(P3):,} points", flush=True)

    up = np.load(a.plane)[:3] if a.plane else None
    dev = "cuda"
    dmodel = AutoModelForDepthEstimation.from_pretrained(a.depth_model, torch_dtype=torch.float16).to(dev).eval()
    smodel = SegformerForSemanticSegmentation.from_pretrained(a.seg_model, torch_dtype=torch.float16).to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    # background loader thread for JPEG decoding
    q = queue.Queue(maxsize=8)

    def feed():
        for im in ims:
            q.put((im, np.asarray(Image.open(os.path.join(a.colmap, "images", im["name"])).convert("RGB"))))
        q.put(None)

    threading.Thread(target=feed, daemon=True).start()

    stats = {}
    n = 0
    while True:
        item = q.get()
        if item is None:
            break
        im, rgb = item
        H0, W0 = rgb.shape[:2]
        h0, w0 = H0 // a.reduce, W0 // a.reduce
        k = 0
        if up is not None:  # quarter turns (np.rot90) that make the image upright
            u = im["R"] @ up  # up in camera coordinates; image y points down
            k = {(-1, 0): 0, (1, 0): 2, (0, -1): -1, (0, 1): 1}[
                (int(np.sign(u[1])), 0) if abs(u[1]) >= abs(u[0]) else (0, int(np.sign(u[0])))]
        rgb = np.ascontiguousarray(np.rot90(rgb, k))
        H, W = rgb.shape[:2]
        h, w = (h0, w0) if k % 2 == 0 else (w0, h0)
        x = torch.from_numpy(rgb).to(dev).permute(2, 0, 1)[None].float() / 255
        x = (x - mean) / std
        with torch.no_grad():
            s = a.depth_size / max(H, W)
            dh, dw = round(H * s / 14) * 14, round(W * s / 14) * 14
            disp = dmodel(pixel_values=F.interpolate(x, (dh, dw), mode="bilinear", align_corners=False).half()
                          ).predicted_depth.float()[:, None]
            disp = F.interpolate(disp, (h, w), mode="bilinear", align_corners=False)[0, 0]
            logits = smodel(pixel_values=F.interpolate(x, (640, int(640 * W / H) // 32 * 32),
                                                       mode="bilinear", align_corners=False).half()).logits
            lab = F.interpolate(logits.float(), (h, w), mode="bilinear", align_corners=False).argmax(1)[0]
        lab = np.ascontiguousarray(np.rot90(lab.cpu().numpy(), -k))
        disp = np.ascontiguousarray(np.rot90(disp.cpu().numpy(), -k))
        h, w = h0, w0
        mask = np.zeros((h, w), np.uint8)
        mask[lab == ADE_SKY] = 1
        mask[np.isin(lab, ADE_TRANSIENT)] = 2
        Image.fromarray(mask).save(os.path.join(a.out, "masks", im["name"].rsplit(".", 1)[0] + ".png"))

        # sparse depth from COLMAP points
        idx = lut[im["pid"]]
        ok = idx >= 0
        Xc = P3[idx[ok]] @ im["R"].T + im["t"]
        uv = im["uv"][ok]
        z = Xc[:, 2]
        px = np.clip((uv / a.reduce).astype(int), 0, [w - 1, h - 1])
        good = (z > 1e-3) & (mask[px[:, 1], px[:, 0]] == 0)
        rec = {"n_points": int(good.sum()), "rot90": k}
        inv = np.zeros((h, w), np.float16)
        if good.sum() >= 50:
            d = disp[px[good, 1], px[good, 0]]
            ca, cb, inl = robust_affine(d, 1 / z[good])
            pred = ca * disp + cb
            valid = (pred > 1e-4) & (mask != 1)
            inv[valid] = pred[valid]
            res = np.abs(ca * d + cb - 1 / z[good]) / (1 / z[good])
            rec.update(a=ca, b=cb, inlier_frac=inl, median_rel_err=float(np.median(res)), ok=bool(ca > 0 and inl > 0.5))
            if not rec["ok"]:
                inv[:] = 0
        else:
            rec["ok"] = False
        np.save(os.path.join(a.out, "depth", im["name"].rsplit(".", 1)[0] + ".npy"), inv)
        stats[im["name"]] = rec
        n += 1
        if n % 50 == 0:
            oks = [r for r in stats.values() if r["ok"]]
            print(f"{n}/{len(ims)}  fitted {len(oks)}  median rel err "
                  f"{np.median([r['median_rel_err'] for r in oks]) if oks else float('nan'):.3f}", flush=True)
    json.dump(stats, open(os.path.join(a.out, "depth_fit.json"), "w"), indent=1)
    oks = [r for r in stats.values() if r["ok"]]
    print(f"done: {len(oks)}/{len(stats)} depth maps fitted; median rel err "
          f"{np.median([r['median_rel_err'] for r in oks]):.3f}")


if __name__ == "__main__":
    main()
