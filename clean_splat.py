#!/usr/bin/env python3
"""Remove floaters from a 3D Gaussian Splat PLY. The input is only read, never changed.

Usage: /usr/bin/python3 clean_splat.py INPUT.ply OUTPUT.ply [options]
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--min-opacity", type=float, default=0.02)
    ap.add_argument("--max-scale", type=float, default=1.0, help="largest axis, scene units")
    ap.add_argument("--needle-ratio", type=float, default=20.0, help="longest / middle axis")
    ap.add_argument("--needle-length", type=float, default=0.1)
    ap.add_argument("--box-pct", type=float, default=0.5, help="box is the PCT to 100-PCT percentile range")
    ap.add_argument("--box-margin", type=float, default=0.25, help="margin around the box, as a fraction of its size")
    ap.add_argument("--far-radius", type=float, default=0,
                    help="if > 0: splats farther than this from the scene centre (median position) are background"
                         " (sky, distant buildings) and are only checked for opacity; the box test is skipped")
    ap.add_argument("--crop-plane", help="plane.npy from difix_offpath/scripts/analyze_scene.py (up vector, floor point);"
                    " with --crop-cameras, crops to a ground-aligned box around the cameras")
    ap.add_argument("--crop-cameras", help="COLMAP sparse/0 folder (text format)")
    ap.add_argument("--crop-margin", type=float, default=10.0, help="horizontal margin beyond the cameras, scene units")
    ap.add_argument("--crop-below", type=float, default=3.0, help="keep this far below the floor")
    ap.add_argument("--crop-above", type=float, default=15.0, help="keep this far above the floor")
    ap.add_argument("--knn", type=int, default=16)
    ap.add_argument("--knn-factor", type=float, default=4.0,
                    help="drop if mean neighbor distance > factor * 95th percentile")
    ap.add_argument("--voxel", type=float, default=0.25)
    ap.add_argument("--min-cluster", type=int, default=500)
    a = ap.parse_args()

    if os.path.exists(a.output):
        sys.exit(f"Refusing to overwrite {a.output}")

    with open(a.input, "rb") as f:
        header = []
        while True:
            line = f.readline()
            header.append(line)
            if line.strip() == b"end_header":
                break
        names = [l.split()[-1].decode() for l in header if l.startswith(b"property")]
        count = next(int(l.split()[-1]) for l in header if l.startswith(b"element vertex"))
        data = np.fromfile(f, dtype=[(n, "<f4") for n in names], count=count)

    xyz = np.stack([data[k] for k in "xyz"], 1).astype(np.float64)
    scale = np.sort(np.exp(np.stack([data[f"scale_{i}"] for i in range(3)], 1)), axis=1)
    opacity = 1 / (1 + np.exp(-data["opacity"]))
    keep = np.isfinite(xyz).all(1)

    def apply(label, bad):
        nonlocal keep
        print(f"{label:16s} removed {int((keep & bad).sum()):8d}")
        keep &= ~bad

    apply("low opacity", opacity < a.min_opacity)
    if a.crop_plane and a.crop_cameras:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "difix_offpath", "scripts"))
        from colmap_text import load_scene
        pl = np.load(a.crop_plane)
        up, p0 = pl[:3] / np.linalg.norm(pl[:3]), pl[3:]
        e1 = np.array([1.0, 0, 0]) - up[0] * up
        e1 /= np.linalg.norm(e1)
        basis = np.stack([e1, np.cross(up, e1), up])
        cams = np.array([np.linalg.inv(i["viewmat"])[:3, 3] for i in load_scene(a.crop_cameras)])
        c2 = (cams - p0) @ basis[:2].T
        lo2, hi2 = c2.min(0) - a.crop_margin, c2.max(0) + a.crop_margin
        loc = (xyz - p0) @ basis.T
        inside = ((loc[:, :2] >= lo2) & (loc[:, :2] <= hi2)).all(1) \
            & (loc[:, 2] >= -a.crop_below) & (loc[:, 2] <= a.crop_above)
        print(f"crop box         {hi2[0] - lo2[0]:.1f} x {hi2[1] - lo2[1]:.1f} units, "
              f"{a.crop_below} below to {a.crop_above} above the floor")
        apply("outside crop", ~inside)
        a.far_radius = 1e30  # box test below is replaced by the crop

    near = np.ones(len(data), bool)
    if a.far_radius > 0:
        centre = np.median(xyz[keep], axis=0)
        near = np.linalg.norm(xyz - centre, axis=1) <= a.far_radius
        print(f"background       kept {int((keep & ~near).sum()):8d} splats beyond {a.far_radius} units"
              f" (only the opacity test applies)")

    apply("oversized", near & (scale[:, 2] > a.max_scale))
    apply("needles", near & (scale[:, 2] > a.needle_length)
          & (scale[:, 2] > a.needle_ratio * np.maximum(scale[:, 1], 1e-12)))

    if a.far_radius <= 0:
        lo, hi = np.percentile(xyz[keep], [a.box_pct, 100 - a.box_pct], axis=0)
        pad = (hi - lo) * a.box_margin
        apply("outside box", ((xyz < lo - pad) | (xyz > hi + pad)).any(1))
    keep_all = keep
    keep = keep & near  # the neighbour tests below run on the near scene only

    idx = np.flatnonzero(keep)
    dist, _ = cKDTree(xyz[idx]).query(xyz[idx], k=a.knn + 1, workers=-1)
    mean = dist[:, 1:].mean(1)
    bad = np.zeros(len(data), bool)
    bad[idx[mean > a.knn_factor * np.percentile(mean, 95)]] = True
    apply("isolated", bad)

    idx = np.flatnonzero(keep)
    cell = np.floor((xyz[idx] - xyz[idx].min(0)) / a.voxel).astype(np.int64)
    grid = np.zeros(cell.max(0) + 1, bool)
    grid[tuple(cell.T)] = True
    labels, _ = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    point_label = labels[tuple(cell.T)]
    bad = np.zeros(len(data), bool)
    bad[idx[np.bincount(point_label)[point_label] < a.min_cluster]] = True
    apply("small clusters", bad)
    keep = keep | (keep_all & ~near)

    out = data[keep]
    print(f"kept {len(out)} of {len(data)} ({100 * len(out) / len(data):.1f}%)")

    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    with open(a.output, "xb") as f:
        for line in header:
            if line.startswith(b"element vertex"):
                line = f"element vertex {len(out)}\n".encode()
            f.write(line)
        out.tofile(f)


if __name__ == "__main__":
    main()
