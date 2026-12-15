"""Render views of a splat scene from positions off the capture path.

Cameras are placed over open floor (found from the splats themselves), at eye height and at raised heights,
looking in several directions. Writes PNG renders and cameras.json.

Usage: python render_offpath.py SPLAT.ply PLANE.npy OUT_DIR [options]
"""
import argparse
import json
import math
import os

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

from splat_io import read_splat


def look_at(eye, target, up):
    f = target - eye
    f /= np.linalg.norm(f)
    down = -up
    r = np.cross(down, f)
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])  # rows: camera x (right), y (down), z (forward), OpenCV
    vm = np.eye(4)
    vm[:3, :3] = R
    vm[:3, 3] = -R @ eye
    return vm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("splat")
    ap.add_argument("plane")
    ap.add_argument("out")
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--hfov", type=float, default=69.0, help="degrees; iPhone main camera is about 69")
    ap.add_argument("--heights", type=float, nargs="+", default=[0.6, 1.5, 2.5],
                    help="camera heights above the floor, scene units; 0.6 is roughly eye height")
    ap.add_argument("--yaws", type=int, default=6, help="view directions per position")
    ap.add_argument("--positions", type=int, default=10, help="floor positions sampled")
    ap.add_argument("--wall-clearance", type=float, default=1.0, help="min distance to obstacles, scene units")
    ap.add_argument("--cell", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layout", help="find open floor from this PLY instead (camera placement only)")
    ap.add_argument("--sky", help="sky_XXXXXX.pt from train.py; composited behind the splats")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    pl = np.load(a.plane)
    up, p0 = pl[:3], pl[3:]
    s = read_splat(a.splat)
    lay = read_splat(a.layout) if a.layout else s  # splat used to find open floor
    xyz = lay["means"].astype(np.float64)
    op = 1 / (1 + np.exp(-lay["opacities"]))
    h = (xyz - p0) @ up

    # Top-down map on the two axes most orthogonal to up.
    ax = [i for i in np.argsort(np.abs(up))[:2]]
    solid = op > 0.3
    obst = solid & (h > 0.3) & (h < 2.0)
    floor = solid & (np.abs(h) < 0.15)
    lo = np.percentile(xyz[solid][:, ax], 1, axis=0) - 1
    hi = np.percentile(xyz[solid][:, ax], 99, axis=0) + 1
    shape = np.ceil((hi - lo) / a.cell).astype(int)

    def grid(mask, thr):
        ij = np.floor((xyz[mask][:, ax] - lo) / a.cell).astype(int)
        ok = ((ij >= 0) & (ij < shape)).all(1)
        H = np.zeros(shape, int)
        np.add.at(H, tuple(ij[ok].T), 1)
        return H > thr

    O, F = grid(obst, 30), grid(floor, 20)
    clear = ndimage.distance_transform_edt(~O) * a.cell
    free = F & ~O & (clear >= a.wall_clearance)
    # keep the largest connected open area (the courtyard)
    lab, n = ndimage.label(free)
    if n == 0:
        raise SystemExit("no open floor found; lower --wall-clearance")
    free = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    cells = np.argwhere(free)
    print(f"open floor cells: {len(cells)}")

    rng = np.random.default_rng(a.seed)
    # spread positions: farthest-point sampling over open cells
    pts = (cells + 0.5) * a.cell + lo
    chosen = [rng.integers(len(pts))]
    dmin = np.linalg.norm(pts - pts[chosen[0]], axis=1)
    for _ in range(min(a.positions, len(pts)) - 1):
        chosen.append(int(np.argmax(dmin)))
        dmin = np.minimum(dmin, np.linalg.norm(pts - pts[chosen[-1]], axis=1))

    # tangent basis on the floor plane
    e1 = np.zeros(3); e1[ax[0]] = 1
    e1 -= (e1 @ up) * up; e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)

    dev = "cuda"
    from gsplat import rasterization
    means = torch.tensor(s["means"], device=dev)
    quats = torch.tensor(s["quats"], device=dev)
    scales = torch.exp(torch.tensor(s["scales"], device=dev))
    opac = torch.sigmoid(torch.tensor(s["opacities"], device=dev))
    colors = torch.tensor(s["sh0"], device=dev)[:, None]
    deg = 0
    if "shN" in s:
        colors = torch.cat([colors, torch.tensor(s["shN"], device=dev)], 1)
        deg = int(math.isqrt(colors.shape[1]) - 1)

    sky = None
    if a.sky:
        from train import Sky, ray_dirs
        sky = Sky(up).to(dev)
        sky.load_state_dict(torch.load(a.sky, map_location=dev))
    W, Hh = a.width, a.height
    fx = (W / 2) / math.tan(math.radians(a.hfov) / 2)
    K = torch.tensor([[fx, 0, W / 2], [0, fx, Hh / 2], [0, 0, 1]], device=dev, dtype=torch.float32)

    cams = []
    for pi, c in enumerate(chosen):
        # point on the floor plane under the 2D cell centre
        q = np.zeros(3)
        q[ax[0]], q[ax[1]] = pts[c]
        k = 3 - sum(ax)  # the remaining (mostly-up) axis
        q[k] = p0[k] - ((q - p0) @ up - (q[k] - p0[k]) * up[k]) / up[k]
        yaw0 = rng.uniform(0, 2 * math.pi)
        for hh in a.heights:
            eye = q + hh * up
            pitch = -math.atan2(hh - 0.6, 6.0)  # raised cameras look a little down
            for yi in range(a.yaws):
                yaw = yaw0 + 2 * math.pi * yi / a.yaws
                fwd = math.cos(pitch) * (math.cos(yaw) * e1 + math.sin(yaw) * e2) + math.sin(pitch) * up
                vm = look_at(eye, eye + fwd, up)
                with torch.no_grad():
                    rgb, alpha, _ = rasterization(
                        means, quats, scales, opac, colors,
                        torch.tensor(vm, device=dev, dtype=torch.float32)[None], K[None],
                        W, Hh, sh_degree=deg, near_plane=0.05, far_plane=1e4)
                    if sky is not None:
                        rgb = rgb + (1 - alpha) * sky(ray_dirs(vm, K, W, Hh))[None]
                img = (rgb[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                name = f"p{pi:02d}_h{hh:.1f}_y{yi}.png"
                Image.fromarray(img).save(os.path.join(a.out, name))
                cams.append({"file": name, "viewmat_w2c_opencv": vm.tolist(),
                             "K": K.cpu().tolist(), "width": W, "height": Hh,
                             "height_above_floor": hh,
                             "coverage": float((alpha[0] > 0.5).float().mean())})
        print(f"position {pi + 1}/{len(chosen)} done")

    with open(os.path.join(a.out, "cameras.json"), "w") as f:
        json.dump({"source": os.path.abspath(a.splat), "cameras": cams}, f, indent=1)
    print(f"wrote {len(cams)} renders to {a.out}")


if __name__ == "__main__":
    main()
