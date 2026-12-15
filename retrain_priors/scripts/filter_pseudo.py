"""Pick which Difix views to train on, without looking at them by eye.

Difix changes a good render a little and a broken one a lot (that is where it invents
"scaffolding" or glass). So a view is dropped when the LPIPS distance between the render
and the Difix output is in the top --drop-frac of the round, or when the render covers
less than --min-coverage of the image. Writes ROUND_DIR/keep.json and filter.json, and
a contact sheet of the dropped views (dropped.jpg).

Usage: python filter_pseudo.py ROUND_DIR   (has renders/cameras.json, renders/*.png, fixed/*.png)
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("round")
    ap.add_argument("--drop-frac", type=float, default=0.15)
    ap.add_argument("--min-coverage", type=float, default=0.9)
    a = ap.parse_args()

    cams = json.load(open(os.path.join(a.round, "renders", "cameras.json")))["cameras"]
    lp = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cuda()

    def t(p):
        im = Image.open(p).convert("RGB")
        im = im.resize((im.width // 2, im.height // 2))
        return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)[None].float().cuda() / 255

    rows = []
    with torch.no_grad():
        for c in cams:
            fx = os.path.join(a.round, "fixed", c["file"])
            if not os.path.exists(fx):
                continue
            d = float(lp(t(os.path.join(a.round, "renders", c["file"])), t(fx)))
            rows.append(dict(file=c["file"], lpips=d, coverage=c["coverage"]))
    thr = float(np.quantile([r["lpips"] for r in rows], 1 - a.drop_frac))
    keep = []
    for r in rows:
        why = []
        if r["lpips"] > thr:
            why.append(f"lpips {r['lpips']:.3f} > {thr:.3f}")
        if r["coverage"] < a.min_coverage:
            why.append(f"coverage {r['coverage']:.2f}")
        r["kept"], r["reason"] = not why, ", ".join(why)
        if not why:
            keep.append(r["file"])
    json.dump(keep, open(os.path.join(a.round, "keep.json"), "w"), indent=1)
    json.dump(rows, open(os.path.join(a.round, "filter.json"), "w"), indent=1)
    # cameras.json next to fixed/ for train.py
    json.dump(json.load(open(os.path.join(a.round, "renders", "cameras.json"))),
              open(os.path.join(a.round, "cameras.json"), "w"))
    dropped = [r["file"] for r in rows if not r["kept"]]
    print(f"kept {len(keep)}, dropped {len(dropped)} (LPIPS threshold {thr:.3f})")
    if dropped:
        tiles = [np.asarray(Image.open(os.path.join(a.round, "fixed", f)).convert("RGB").resize((256, 192)))
                 for f in dropped]
        while len(tiles) % 8:
            tiles.append(np.zeros_like(tiles[0]))
        sheet = np.concatenate([np.concatenate(tiles[i:i + 8], 1) for i in range(0, len(tiles), 8)], 0)
        Image.fromarray(sheet).save(os.path.join(a.round, "dropped.jpg"), quality=85)


if __name__ == "__main__":
    main()
