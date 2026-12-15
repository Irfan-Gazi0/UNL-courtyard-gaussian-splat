"""Compare the old splat and the new one.

1. Held-out photos (every 8th, the same ones train.py leaves out): PSNR after a colour
   fit, on all pixels and on non-sky pixels. The old splat has no sky model, so its
   non-sky score is the fair one. Note: the old splat may have trained on these photos.
2. Off-path views (cameras.json from an earlier off-path render): old | new, side by side.

Usage: python compare.py COLMAP_DIR PRIORS_DIR OLD.ply NEW_RUN_DIR STEP OUT_DIR --cams CAMERAS.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colmap_text import load_scene  # noqa: E402
from splat_io import read_splat  # noqa: E402
from train import Sky, evaluate, ray_dirs, render, DEV  # noqa: E402


def load_P(path):
    s = read_splat(path)
    P = {k: torch.tensor(s[k], device=DEV) for k in ("means", "scales", "quats", "opacities")}
    P["sh0"] = torch.tensor(s["sh0"], device=DEV)[:, None].contiguous()
    P["shN"] = torch.tensor(s["shN"], device=DEV).contiguous()
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("colmap")
    ap.add_argument("priors")
    ap.add_argument("old")
    ap.add_argument("run")
    ap.add_argument("step", type=int)
    ap.add_argument("out")
    ap.add_argument("--cams", required=True)
    ap.add_argument("--n-views", type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ims = load_scene(os.path.join(a.colmap, "sparse", "0"))
    for im in ims:
        stem = im["name"].rsplit(".", 1)[0]
        im["path"] = os.path.join(a.colmap, "images", im["name"])
        im["mask"] = os.path.join(a.priors, "masks", stem + ".png")
    hold = ims[::8]

    plane = np.load(os.path.join(a.priors, "plane.npy"))
    sky = Sky(plane[:3]).to(DEV)
    sky.load_state_dict(torch.load(os.path.join(a.run, f"sky_{a.step:06d}.pt"), map_location=DEV))
    old = load_P(a.old)
    new = load_P(os.path.join(a.run, f"splat_{a.step:06d}.ply"))

    res = {"old": evaluate(old, None, hold, 2), "new": evaluate(new, sky, hold, 2),
           "new_without_sky": evaluate(new, None, hold, 2),
           "splats": {"old": int(old["means"].shape[0]), "new": int(new["means"].shape[0])}}
    print(json.dumps(res, indent=1))
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)

    cams = json.load(open(a.cams))["cameras"]
    pick = cams[:: max(1, len(cams) // a.n_views)][:a.n_views]
    rows = []
    with torch.no_grad():
        for c in pick:
            vm, K, W, H = np.array(c["viewmat_w2c_opencv"]), np.array(c["K"]), c["width"], c["height"]
            o, _, _, _ = render(old, vm, K, W, H, 3)
            n, al, _, _ = render(new, vm, K, W, H, 3)
            n = n + (1 - al[..., None]) * sky(ray_dirs(vm, K, W, H))
            row = torch.cat([o, n], 1).clamp(0, 1).cpu().numpy()
            rows.append((row * 255).astype(np.uint8))
    Image.fromarray(np.concatenate(rows, 0)).resize(
        (rows[0].shape[1] // 2, len(rows) * rows[0].shape[0] // 2)).save(
        os.path.join(a.out, "offpath_old_vs_new.jpg"), quality=88)
    rows = []
    with torch.no_grad():
        for im in hold[:: max(1, len(hold) // 6)][:6]:
            K = im["K"].copy(); K[:2] /= 4
            W, H = im["width"] // 4, im["height"] // 4
            gt = np.asarray(Image.open(im["path"]).convert("RGB").resize((W, H)))
            o, _, _, _ = render(old, im["viewmat"], K, W, H, 3)
            n, al, _, _ = render(new, im["viewmat"], K, W, H, 3)
            n = n + (1 - al[..., None]) * sky(ray_dirs(im["viewmat"], K, W, H))
            r = torch.cat([o, n], 1).clamp(0, 1).cpu().numpy()
            rows.append(np.concatenate([(r * 255).astype(np.uint8)[:, :W], gt, (r * 255).astype(np.uint8)[:, W:]], 1))
    w = min(r.shape[1] for r in rows)
    Image.fromarray(np.concatenate([r[:, :w] for r in rows], 0)).save(
        os.path.join(a.out, "photos_old_gt_new.jpg"), quality=88)


if __name__ == "__main__":
    main()
