"""Run Difix (single-step diffusion artifact removal) on rendered views.

Writes fixed images and side-by-side comparisons (left: render, right: Difix).

Usage: python run_difix.py RENDER_DIR OUT_DIR [--difix-src PATH]
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("renders")
    ap.add_argument("out")
    ap.add_argument("--difix-src", default=os.path.join(os.path.dirname(__file__), "..", "Difix3D", "src"))
    ap.add_argument("--model", default="nvidia/difix")
    ap.add_argument("--timestep", type=int, default=199)
    a = ap.parse_args()

    sys.path.insert(0, os.path.abspath(a.difix_src))
    from pipeline_difix import DifixPipeline

    os.makedirs(os.path.join(a.out, "fixed"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "compare"), exist_ok=True)
    pipe = DifixPipeline.from_pretrained(a.model, trust_remote_code=True)
    pipe.set_progress_bar_config(disable=True)
    pipe.to("cuda")

    files = sorted(glob.glob(os.path.join(a.renders, "*.png")))
    for i, fn in enumerate(files):
        img = Image.open(fn).convert("RGB")
        with torch.no_grad():
            out = pipe("remove degradation", image=img, num_inference_steps=1,
                       timesteps=[a.timestep], guidance_scale=0.0).images[0]
        out = out.resize(img.size, Image.LANCZOS)
        name = os.path.basename(fn)
        out.save(os.path.join(a.out, "fixed", name))
        cmp = np.concatenate([np.asarray(img), np.asarray(out)], 1)
        Image.fromarray(cmp).save(os.path.join(a.out, "compare", name.replace(".png", ".jpg")), quality=90)
        print(f"{i + 1}/{len(files)} {name}", flush=True)


if __name__ == "__main__":
    main()
