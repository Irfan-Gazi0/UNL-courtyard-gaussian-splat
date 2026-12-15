"""Fine-tune a 3DGS splat on Difix-fixed off-path views mixed with the real photos.

The splat's geometry and colours are optimised from where they are (no densification),
so it keeps its look on the capture path while the off-path views pull floaters and
smears out. Each real photo gets its own learnable 3x4 colour correction, because the
original training used per-image exposure/colour models (PPISP + bilateral grid) that
are not stored in the PLY; without it the splat colours would drift towards each
photo's exposure.

Steps:
 1. Filter the Difix views: render expected depth from the input splat and drop views
    where much of the image is very close to the camera (camera inside a floater cloud,
    where Difix hallucinates "scaffolding"). Names listed with --exclude are dropped too.
 2. Fit an initial colour correction per training photo by least squares (low res).
 3. Train for --steps steps, picking a Difix view with probability --difix-prob,
    otherwise a real photo.
 4. Evaluate held-out photos (every --holdout-every-th) and held-out Difix views before
    and after, write comparison sheets, and save the new PLY (low-opacity splats pruned).

Usage (from difix_offpath/):
  python scripts/finetune.py SPLAT.ply COLMAP_DIR OUT_DIR
     [--renders work/renders] [--difix work/difix/fixed] [--steps 6000] ...
COLMAP_DIR holds images/ and sparse/0/ (text or binary is not checked: text expected).
"""
import argparse
import fnmatch
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colmap_text import load_scene  # noqa: E402
from splat_io import read_splat  # noqa: E402

from fused_ssim import fused_ssim  # noqa: E402
from gsplat import rasterization  # noqa: E402

DEV = "cuda"


# ----------------------------------------------------------------------------- io

def read_ply_names(path):
    with open(path, "rb") as f:
        names = []
        while True:
            line = f.readline()
            if line.strip() == b"end_header":
                break
            if line.startswith(b"property"):
                names.append(line.split()[-1].decode())
    return names


def write_ply(path, P, names):
    """Write params back with the same property order as the input PLY."""
    n = P["means"].shape[0]
    cols = {}
    m = P["means"].detach().cpu().numpy()
    for i, k in enumerate("xyz"):
        cols[k] = m[:, i]
    for k in ("nx", "ny", "nz"):
        cols[k] = np.zeros(n, np.float32)
    dc = P["sh0"].detach().cpu().numpy().reshape(n, 3)
    for i in range(3):
        cols[f"f_dc_{i}"] = dc[:, i]
    if "shN" in P:
        r = P["shN"].detach().cpu().numpy().transpose(0, 2, 1).reshape(n, -1)  # channel-major
        for i in range(r.shape[1]):
            cols[f"f_rest_{i}"] = r[:, i]
    cols["opacity"] = P["opacities"].detach().cpu().numpy()
    s = P["scales"].detach().cpu().numpy()
    q = F.normalize(P["quats"].detach(), dim=-1).cpu().numpy()
    for i in range(3):
        cols[f"scale_{i}"] = s[:, i]
    for i in range(4):
        cols[f"rot_{i}"] = q[:, i]
    missing = [k for k in names if k not in cols]
    if missing:
        raise ValueError(f"cannot write properties {missing}")
    arr = np.empty(n, dtype=[(k, "<f4") for k in names])
    for k in names:
        arr[k] = cols[k]
    hdr = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    hdr += "".join(f"property float {k}\n" for k in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(hdr.encode())
        arr.tofile(f)


def load_rgb(path, reduce=1):
    # No EXIF rotation: the COLMAP intrinsics match the stored pixel layout.
    im = Image.open(path).convert("RGB")
    if reduce > 1:
        im = im.reduce(reduce)
    return torch.from_numpy(np.asarray(im).copy())  # uint8 HxWx3


class Views(torch.utils.data.Dataset):
    def __init__(self, items, reduce=1):
        self.items, self.reduce = items, reduce

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return i, load_rgb(self.items[i]["path"], self.items[i].get("reduce", self.reduce))


def loader(items, reduce, shuffle, workers):
    ds = Views(items, reduce)
    while True:
        dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=shuffle, num_workers=workers,
                                         persistent_workers=False, prefetch_factor=4 if workers else None)
        for x in dl:
            yield x
        if not shuffle:
            return


def K_for(item, reduce):
    K = item["K"].copy()
    K[:2] /= reduce
    return K


# ----------------------------------------------------------------------------- render

def render(P, viewmat, K, W, H, mode="RGB", sh_degree=3):
    colors = torch.cat([P["sh0"], P["shN"]], 1) if "shN" in P else P["sh0"]
    out, alpha, _ = rasterization(
        P["means"], P["quats"], torch.exp(P["scales"]), torch.sigmoid(P["opacities"]), colors,
        torch.as_tensor(viewmat, device=DEV, dtype=torch.float32)[None],
        torch.as_tensor(K, device=DEV, dtype=torch.float32)[None],
        W, H, sh_degree=sh_degree, packed=True, near_plane=0.01, far_plane=1e4, render_mode=mode)
    return out[0], alpha[0]


def psnr(a, b):
    return float(-10 * torch.log10(((a - b) ** 2).mean().clamp_min(1e-10)))


def fit_affine(pred, gt):
    """Least-squares 3x4 colour map from pred to gt (HxWx3 tensors), as a (3,4) tensor."""
    X = torch.cat([pred.reshape(-1, 3), torch.ones_like(pred.reshape(-1, 3)[:, :1])], 1).double()
    Y = gt.reshape(-1, 3).double()
    A = torch.linalg.lstsq(X, Y).solution  # (4,3)
    return A.T.float()


def apply_cc(img, cc):
    return img @ cc[:, :3].T + cc[:, 3]


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("splat")
    ap.add_argument("colmap", help="folder with images/ and sparse/0/")
    ap.add_argument("out")
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    ap.add_argument("--renders", default=os.path.join(here, "work", "renders"), help="has cameras.json")
    ap.add_argument("--difix", default=os.path.join(here, "work", "difix", "fixed"))
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--difix-prob", type=float, default=0.3, help="chance a step uses a Difix view")
    ap.add_argument("--difix-weight", type=float, default=0.5, help="loss weight of Difix views")
    ap.add_argument("--ssim-lambda", type=float, default=0.2)
    ap.add_argument("--real-reduce", type=int, default=1, help="downscale factor for real photos")
    ap.add_argument("--holdout-every", type=int, default=8, help="hold out every n-th photo (0: none)")
    ap.add_argument("--difix-holdout-every", type=int, default=10, help="hold out every n-th kept Difix view")
    ap.add_argument("--near-dist", type=float, default=0.5, help="scene units; 'near' for the filter")
    ap.add_argument("--max-near-frac", type=float, default=0.10,
                    help="drop a Difix view if more than this fraction of pixels is nearer than --near-dist")
    ap.add_argument("--min-coverage", type=float, default=0.9)
    ap.add_argument("--exclude", nargs="*", default=[], help="glob patterns of Difix views to drop, e.g. 'p03_*'")
    ap.add_argument("--filter-only", action="store_true", help="stop after writing the filter report")
    ap.add_argument("--lr-scale", type=float, default=1.0, help="multiplies all splat learning rates")
    ap.add_argument("--prune-opacity", type=float, default=0.005)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    report = {"args": vars(a)}

    # ---- splat
    s = read_splat(a.splat)
    names = read_ply_names(a.splat)
    P = {
        "means": torch.tensor(s["means"], device=DEV),
        "scales": torch.tensor(s["scales"], device=DEV),
        "quats": torch.tensor(s["quats"], device=DEV),
        "opacities": torch.tensor(s["opacities"], device=DEV),
        "sh0": torch.tensor(s["sh0"], device=DEV)[:, None].contiguous(),
    }
    if "shN" in s:
        P["shN"] = torch.tensor(s["shN"], device=DEV).contiguous()
    sh_deg = int(math.isqrt(1 + (P["shN"].shape[1] if "shN" in P else 0)) - 1)
    print(f"splats: {P['means'].shape[0]:,}  sh degree {sh_deg}")

    # ---- real photos
    ims = load_scene(os.path.join(a.colmap, "sparse", "0"))
    for im in ims:
        im["path"] = os.path.join(a.colmap, "images", im["name"])
    hold = [i for k, i in enumerate(ims) if a.holdout_every and k % a.holdout_every == 0]
    train_real = [i for k, i in enumerate(ims) if not (a.holdout_every and k % a.holdout_every == 0)]
    print(f"photos: {len(train_real)} train, {len(hold)} held out")

    # ---- Difix views + filter
    cams = json.load(open(os.path.join(a.renders, "cameras.json")))["cameras"]
    dviews, freport = [], []
    with torch.no_grad():
        for c in cams:
            vm, K, W, H = np.array(c["viewmat_w2c_opencv"]), np.array(c["K"]), c["width"], c["height"]
            out, alpha = render(P, vm, K, W, H, mode="RGB+ED", sh_degree=sh_deg)
            depth = out[..., 3]
            cov = float((alpha[..., 0] > 0.5).float().mean())
            near = float(((depth < a.near_dist) & (alpha[..., 0] > 0.5)).float().mean())
            why = []
            if any(fnmatch.fnmatch(c["file"], p) for p in a.exclude):
                why.append("excluded")
            if near > a.max_near_frac:
                why.append(f"near {near:.2f}")
            if cov < a.min_coverage:
                why.append(f"coverage {cov:.2f}")
            path = os.path.join(a.difix, c["file"])
            if not os.path.exists(path):
                why.append("no difix image")
            freport.append({"file": c["file"], "near_frac": round(near, 4), "coverage": round(cov, 4),
                            "median_depth": float(depth[alpha[..., 0] > 0.5].median()) if cov > 0 else None,
                            "kept": not why, "reason": ", ".join(why)})
            if not why:
                dviews.append(dict(name=c["file"], path=path, viewmat=vm, K=K, width=W, height=H, reduce=1))
    json.dump(freport, open(os.path.join(a.out, "difix_filter.json"), "w"), indent=1)
    dropped = [r for r in freport if not r["kept"]]
    print(f"Difix views: {len(dviews)} kept, {len(dropped)} dropped")
    for r in dropped:
        print(f"  drop {r['file']}: {r['reason']}")
    contact_sheet([os.path.join(a.difix, r["file"]) for r in dropped],
                  os.path.join(a.out, "difix_dropped.jpg"))
    if a.filter_only:
        return
    dhold = [v for k, v in enumerate(dviews) if a.difix_holdout_every and k % a.difix_holdout_every == 0]
    dtrain = [v for k, v in enumerate(dviews) if not (a.difix_holdout_every and k % a.difix_holdout_every == 0)]
    print(f"Difix views: {len(dtrain)} train, {len(dhold)} held out")
    if not dtrain:
        raise SystemExit("no Difix views left to train on")

    # ---- evaluation helpers
    def evaluate(tag):
        res = {}
        with torch.no_grad():
            ps = []
            for k, im in enumerate(hold):
                gt = load_rgb(im["path"], 2).to(DEV).float() / 255
                H, W = gt.shape[:2]
                pred, _ = render(P, im["viewmat"], K_for(im, 2), W, H, sh_degree=sh_deg)
                pred = pred.clamp(0, 1)
                ps.append(psnr(apply_cc(pred, fit_affine(pred, gt)).clamp(0, 1), gt))
            res["holdout_photos_psnr_colorfit"] = float(np.mean(ps)) if ps else None
            dp = []
            for v in dhold:
                gt = load_rgb(v["path"]).to(DEV).float() / 255
                pred, _ = render(P, v["viewmat"], v["K"], v["width"], v["height"], sh_degree=sh_deg)
                dp.append(psnr(pred.clamp(0, 1), gt))
            res["holdout_difix_psnr"] = float(np.mean(dp)) if dp else None
        print(f"[{tag}] held-out photos PSNR (after colour fit) {res['holdout_photos_psnr_colorfit']}, "
              f"held-out Difix views PSNR {res['holdout_difix_psnr']}")
        return res

    def snapshot(views, real=False):
        imgs = []
        with torch.no_grad():
            for v in views:
                r = 2 if real else 1
                K = K_for(v, r) if real else v["K"]
                W, H = (v["width"] // r, v["height"] // r)
                pred, _ = render(P, v["viewmat"], K, W, H, sh_degree=sh_deg)
                imgs.append((pred.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
        return imgs

    show_d = dhold[:6] if dhold else dtrain[:6]
    show_r = hold[:: max(1, len(hold) // 4)][:4]
    before_d, before_r = snapshot(show_d), snapshot(show_r, real=True)
    report["before"] = evaluate("before")

    # ---- initial colour correction for each training photo (low res least squares)
    t0 = time.time()
    cc = torch.zeros(len(train_real), 3, 4, device=DEV)
    cc[:, :, :3] = torch.eye(3, device=DEV)
    with torch.no_grad():
        for idx, img in loader(train_real, 4, False, a.workers):
            im = train_real[idx]
            gt = img.to(DEV).float() / 255
            H, W = gt.shape[:2]
            pred, _ = render(P, im["viewmat"], K_for(im, 4), W, H, sh_degree=sh_deg)
            cc[idx] = fit_affine(pred.clamp(0, 1), gt)
    print(f"colour corrections fitted in {time.time() - t0:.0f}s")
    cc = cc.requires_grad_(True)

    # ---- optimiser
    extent = float(np.median(np.linalg.norm(
        np.array([np.linalg.inv(i["viewmat"])[:3, 3] for i in ims]) - np.median(
            [np.linalg.inv(i["viewmat"])[:3, 3] for i in ims], 0), axis=1)))
    L = a.lr_scale
    lrs = {"means": 1.6e-5 * extent * L, "scales": 2.5e-3 * L, "quats": 5e-4 * L,
           "opacities": 2.5e-2 * L, "sh0": 1.25e-3 * L, "shN": 6e-5 * L}
    for k in P:
        P[k] = P[k].requires_grad_(True)
    opt = torch.optim.Adam([{"params": [P[k]], "lr": lrs[k], "name": k} for k in P], eps=1e-15)
    opt_cc = torch.optim.Adam([cc], lr=1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: 0.1 ** (st / max(1, a.steps)))
    report["scene_extent"], report["lrs"] = extent, lrs

    real_it = loader(train_real, a.real_reduce, True, a.workers)
    dfx_it = loader(dtrain, 1, True, 2)

    t0 = time.time()
    run_l = {"real": [], "difix": []}
    for step in range(1, a.steps + 1):
        use_d = random.random() < a.difix_prob
        idx, img = next(dfx_it) if use_d else next(real_it)
        v = dtrain[idx] if use_d else train_real[idx]
        gt = img.to(DEV, non_blocking=True).float() / 255
        H, W = gt.shape[:2]
        K = v["K"] if use_d else K_for(v, a.real_reduce)
        pred, _ = render(P, v["viewmat"], K, W, H, sh_degree=sh_deg)
        if not use_d:
            pred = apply_cc(pred, cc[idx])
        l1 = (pred - gt).abs().mean()
        ssim = fused_ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], padding="valid")
        loss = (1 - a.ssim_lambda) * l1 + a.ssim_lambda * (1 - ssim)
        if use_d:
            loss = loss * a.difix_weight
        else:
            loss = loss + 1e-2 * ((cc[idx, :, :3] - torch.eye(3, device=DEV)) ** 2).sum()
        loss.backward()
        opt.step(); opt.zero_grad(set_to_none=True)
        if not use_d:
            opt_cc.step()
        opt_cc.zero_grad(set_to_none=True)
        sched.step()
        run_l["difix" if use_d else "real"].append(loss.item())
        if step % 250 == 0 or step == a.steps:
            el = time.time() - t0
            print(f"step {step}/{a.steps}  loss real {np.mean(run_l['real'][-200:]):.4f} "
                  f"difix {np.mean(run_l['difix'][-200:]) if run_l['difix'] else 0:.4f}  "
                  f"{el / step:.3f}s/step  eta {el / step * (a.steps - step) / 60:.1f} min", flush=True)

    for k in P:
        P[k] = P[k].detach()
    report["after"] = evaluate("after")

    # ---- prune and save
    keep = torch.sigmoid(P["opacities"]) >= a.prune_opacity
    report["splats_before"] = int(keep.numel())
    report["splats_after"] = int(keep.sum())
    after_d, after_r = snapshot(show_d), snapshot(show_r, real=True)
    P = {k: v[keep] for k, v in P.items()}
    out_ply = os.path.join(a.out, "splat_finetuned.ply")
    write_ply(out_ply, P, names)
    print(f"pruned {report['splats_before'] - report['splats_after']:,} splats; wrote {out_ply}")

    # ---- comparison sheets
    rows = []
    for v, b, f in zip(show_d, before_d, after_d):
        t = np.asarray(Image.open(v["path"]).convert("RGB"))
        rows.append(np.concatenate([b, t, f], 1))
    if rows:
        Image.fromarray(np.concatenate(rows, 0)).save(os.path.join(a.out, "compare_offpath.jpg"), quality=88)
    rows = []
    for v, b, f in zip(show_r, before_r, after_r):
        t = np.asarray(load_rgb(v["path"], 2))
        h = min(x.shape[0] for x in (b, t, f)); w = min(x.shape[1] for x in (b, t, f))
        rows.append(np.concatenate([b[:h, :w], t[:h, :w], f[:h, :w]], 1))
    if rows:
        w = min(r.shape[1] for r in rows)
        Image.fromarray(np.concatenate([r[:, :w] for r in rows], 0)).save(
            os.path.join(a.out, "compare_photos.jpg"), quality=88)
    json.dump(report, open(os.path.join(a.out, "report.json"), "w"), indent=1, default=str)
    print("done")


def contact_sheet(paths, out, cols=6, w=256):
    if not paths:
        return
    tiles = []
    for p in paths:
        im = Image.open(p).convert("RGB")
        tiles.append(np.asarray(im.resize((w, int(im.height * w / im.width)))))
    h = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)]
    Image.fromarray(np.concatenate(rows, 0)).save(out, quality=85)


if __name__ == "__main__":
    main()
