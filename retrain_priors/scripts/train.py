"""Train a 3DGS splat from scratch with geometry priors, a sky model and Difix pseudo-views.

Compared with the original training, this adds:
  - Depth prior: rendered inverse depth is pulled towards Depth Anything V2 depth that was
    fitted to the COLMAP points (prep_priors.py). The weight decays over training.
  - Normal consistency: splat normals (shortest axis) are rendered and pulled towards the
    normals of the rendered depth, and towards the normals of the prior depth. A flatness
    term keeps the shortest axis small. This plays the role of the 2DGS-style distortion and
    normal regularisers, which the 3DGS rasteriser does not offer.
  - Sky model: an equirectangular sky texture is composited behind the splats. Pixels that
    SegFormer labels sky push the splat alpha to 0; other pixels push it gently to 1.
  - Transient masking: people and other movers are left out of the photo loss.
  - Difix pseudo-views (--pseudo, from difix rounds) mixed in with a probability and weight.
  - Per-photo 3x4 colour correction (stands in for PPISP / bilateral grid).
Densification is MCMC (gsplat MCMCStrategy), capped at --cap-max splats.

Training can stop at --stop-at and resume with --resume, so Difix rounds can run between.

Usage:
  python train.py COLMAP_DIR PRIORS_DIR OUT_DIR [--steps 50000] [--stop-at N]
                  [--resume CKPT] [--pseudo DIR ...]
"""
import argparse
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
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from colmap_text import load_scene  # noqa: E402

from fused_ssim import fused_ssim  # noqa: E402
from gsplat import rasterization, spherical_harmonics  # noqa: E402
from gsplat.strategy import MCMCStrategy  # noqa: E402

DEV = "cuda"
C0 = 0.28209479177387814


# ----------------------------------------------------------------------------- data

def read_points3d(path, max_pts, rng):
    xyz, rgb = [], []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split(maxsplit=8)
        xyz.append((float(p[1]), float(p[2]), float(p[3])))
        rgb.append((int(p[4]), int(p[5]), int(p[6])))
    xyz, rgb = np.array(xyz, np.float32), np.array(rgb, np.float32) / 255
    if len(xyz) > max_pts:
        sel = rng.choice(len(xyz), max_pts, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]
    return xyz, rgb


class Photos(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        rgb = torch.from_numpy(np.asarray(Image.open(it["path"]).convert("RGB")).copy())
        out = {"idx": i, "rgb": rgb}
        if it.get("depth") and os.path.exists(it["depth"]):
            out["inv"] = torch.from_numpy(np.load(it["depth"]).astype(np.float32))
        if it.get("mask") and os.path.exists(it["mask"]):
            out["mask"] = torch.from_numpy(np.asarray(Image.open(it["mask"])).copy())
        return out


def forever(items, workers):
    ds = Photos(items)
    while True:
        dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=True, num_workers=workers,
                                         persistent_workers=False, prefetch_factor=4 if workers else None)
        for x in dl:
            yield x


def load_pseudo(dirs):
    """Each dir has cameras.json, fixed/ (Difix output) and keep.json (list of kept file names)."""
    views = []
    for d in dirs:
        cams = json.load(open(os.path.join(d, "cameras.json")))["cameras"]
        keep = set(json.load(open(os.path.join(d, "keep.json"))))
        for c in cams:
            if c["file"] in keep:
                views.append(dict(path=os.path.join(d, "fixed", c["file"]), viewmat=np.array(c["viewmat_w2c_opencv"]),
                                  K=np.array(c["K"]), width=c["width"], height=c["height"]))
    return views


# ----------------------------------------------------------------------------- model

class Sky(torch.nn.Module):
    """Equirectangular sky texture around the 'up' axis of the scene."""

    def __init__(self, up, h=512):
        super().__init__()
        up = np.asarray(up, np.float64)
        up /= np.linalg.norm(up)
        e1 = np.eye(3)[np.argmin(np.abs(up))]
        e1 -= (e1 @ up) * up
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(up, e1)
        self.register_buffer("basis", torch.tensor(np.stack([e1, e2, up]), dtype=torch.float32))
        self.tex = torch.nn.Parameter(torch.full((1, 3, h, 2 * h), 0.0))  # logit space, 0 -> 0.5 grey

    def forward(self, dirs):  # dirs [..., 3] world, unit
        d = dirs @ self.basis.T
        lon = torch.atan2(d[..., 1], d[..., 0]) / math.pi  # -1..1
        lat = torch.asin(d[..., 2].clamp(-1, 1)) / (math.pi / 2)  # -1..1 (1 = up)
        grid = torch.stack([lon, -lat], -1)[None]
        flat = grid.reshape(1, -1, 1, 2)
        c = F.grid_sample(self.tex, flat, mode="bilinear", padding_mode="border", align_corners=False)
        return torch.sigmoid(c[0, :, :, 0].T.reshape(*dirs.shape[:-1], 3))


def ray_dirs(viewmat, K, W, H, step=1):
    """World-space unit ray directions for pixel centres, [H/step, W/step, 3]."""
    vm = torch.as_tensor(viewmat, device=DEV, dtype=torch.float32)
    K = torch.as_tensor(K, device=DEV, dtype=torch.float32)
    v, u = torch.meshgrid(torch.arange(0, H, step, device=DEV) + 0.5 * step,
                          torch.arange(0, W, step, device=DEV) + 0.5 * step, indexing="ij")
    d = torch.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
    d = d @ vm[:3, :3]  # camera -> world (R^T d, as row vectors)
    return F.normalize(d, dim=-1)


def quat_to_rot(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def render(P, viewmat, K, W, H, sh_degree, with_normals=False):
    """Returns rgb [H,W,3] (splats only), alpha [H,W], depth [H,W] (expected), normals [H,W,3] or None."""
    vm = torch.as_tensor(viewmat, device=DEV, dtype=torch.float32)[None]
    Kt = torch.as_tensor(K, device=DEV, dtype=torch.float32)[None]
    scales = torch.exp(P["scales"])
    opac = torch.sigmoid(P["opacities"])
    coeffs = torch.cat([P["sh0"], P["shN"]], 1)
    if not with_normals:
        out, alpha, _ = rasterization(P["means"], P["quats"], scales, opac, coeffs, vm, Kt, W, H,
                                      sh_degree=sh_degree, packed=False, render_mode="RGB+ED",
                                      near_plane=0.01, far_plane=1e4)
        return out[0, ..., :3], alpha[0, ..., 0], out[0, ..., 3], None
    K_ = (sh_degree + 1) ** 2
    col = spherical_harmonics(sh_degree, P["means"], vm, coeffs[:, :K_])[0]
    col = torch.clamp_min(col + 0.5, 0.0)
    R = quat_to_rot(P["quats"])
    n = torch.gather(R, 2, P["scales"].argmin(1)[:, None, None].expand(-1, 3, 1))[..., 0]  # [N,3] world
    campos = -vm[0, :3, :3].T @ vm[0, :3, 3]
    flip = ((campos - P["means"]) * n).sum(-1, keepdim=True) < 0
    n = torch.where(flip, -n, n)
    n_cam = n @ vm[0, :3, :3].T
    out, alpha, _ = rasterization(P["means"], P["quats"], scales, opac, torch.cat([col, n_cam, torch.zeros_like(col[:, :1])], -1), vm, Kt, W, H,  # 7 + depth = 8 channels (gsplat-supported)
                                  sh_degree=None, packed=False, render_mode="RGB+ED",
                                  near_plane=0.01, far_plane=1e4)
    o = out[0]
    return o[..., :3], alpha[0, ..., 0], o[..., 7], o[..., 3:6]


def depth_to_normals(depth, K):
    """Camera-space normals from a depth map [h,w] with intrinsics K (for that resolution)."""
    h, w = depth.shape
    v, u = torch.meshgrid(torch.arange(h, device=DEV) + 0.5, torch.arange(w, device=DEV) + 0.5, indexing="ij")
    X = torch.stack([(u - K[0, 2]) / K[0, 0] * depth, (v - K[1, 2]) / K[1, 1] * depth, depth], -1)
    dx = X[1:-1, 2:] - X[1:-1, :-2]
    dy = X[2:, 1:-1] - X[:-2, 1:-1]
    n = F.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    n = torch.where((n[..., 2:] > 0), -n, n)  # face the camera
    return F.pad(n.permute(2, 0, 1), (1, 1, 1, 1)).permute(1, 2, 0)


def apply_cc(img, cc):
    return img @ cc[:, :3].T + cc[:, 3]


def fit_affine(pred, gt, mask=None):
    X = pred.reshape(-1, 3)
    Y = gt.reshape(-1, 3)
    if mask is not None:
        X, Y = X[mask.reshape(-1)], Y[mask.reshape(-1)]
    X = torch.cat([X, torch.ones_like(X[:, :1])], 1).double()
    return torch.linalg.lstsq(X, Y.double()).solution.T.float()


def psnr(a, b, mask=None):
    e = (a - b) ** 2
    e = e[mask] if mask is not None else e
    return float(-10 * torch.log10(e.mean().clamp_min(1e-10)))


# ----------------------------------------------------------------------------- io

PLY_NAMES = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)]
             + ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])


def write_ply(path, means, sh0, shN, opac_logit, log_scales, quats):
    n = means.shape[0]
    rest = shN.transpose(0, 2, 1).reshape(n, -1)
    cols = np.concatenate([means, np.zeros((n, 3), np.float32), sh0.reshape(n, 3), rest,
                           opac_logit.reshape(n, 1), log_scales, quats], 1).astype(np.float32)
    hdr = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    hdr += "".join(f"property float {k}\n" for k in PLY_NAMES) + "end_header\n"
    with open(path, "wb") as f:
        f.write(hdr.encode())
        cols.tofile(f)


def export(P, path, prune=0.005, S=1.0):
    """S: world units per training unit (training runs in a normalised frame)."""
    keep = (torch.sigmoid(P["opacities"]) >= prune).cpu().numpy()
    g = {k: v.detach().cpu().numpy()[keep] for k, v in P.items()}
    g["means"] = g["means"] * S
    g["scales"] = g["scales"] + math.log(S)
    write_ply(path, g["means"], g["sh0"], g["shN"], g["opacities"], g["scales"],
              F.normalize(torch.from_numpy(g["quats"]), dim=-1).numpy())
    return int(keep.sum())


def export_sky_dome(sky, path, center, radius, n=300_000, min_lat_deg=-15):
    """Bake the sky texture into a shell of flat splats, for viewers that only read PLY."""
    i = np.arange(n) + 0.5
    zmin = math.sin(math.radians(min_lat_deg))
    z = 1 - (1 - zmin) * i / n  # uniform in z over [zmin, 1]
    r = np.sqrt(1 - z * z)
    phi = i * math.pi * (3 - math.sqrt(5))
    d_local = np.stack([r * np.cos(phi), r * np.sin(phi), z], 1)
    B = sky.basis.cpu().numpy()
    dirs = d_local @ B  # local -> world
    with torch.no_grad():
        col = sky(torch.tensor(dirs, device=DEV, dtype=torch.float32)).cpu().numpy()
    area = 2 * math.pi * (1 - zmin) * radius ** 2 / n
    s = math.sqrt(area) * 0.9
    means = (center + radius * dirs).astype(np.float32)
    # rotation taking local z to -dir (the disk faces the centre)
    zax = -dirs
    xax = np.cross(np.where(np.abs(zax[:, 2:3]) < 0.9, [[0, 0, 1]], [[1, 0, 0]]), zax)
    xax /= np.linalg.norm(xax, axis=1, keepdims=True)
    yax = np.cross(zax, xax)
    Rm = torch.tensor(np.stack([xax, yax, zax], 2), dtype=torch.float64)
    quats = rotmat_to_quat(Rm).numpy().astype(np.float32)
    log_s = np.log(np.array([[s, s, s * 0.01]], np.float32)).repeat(n, 0)
    sh0 = ((col - 0.5) / C0).astype(np.float32)[:, None, :]
    write_ply(path, means, sh0, np.zeros((n, 15, 3), np.float32), np.full(n, 6.0, np.float32), log_s, quats)


def rotmat_to_quat(R):
    m = R
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    w = torch.sqrt(torch.clamp(1 + t, min=1e-12)) / 2
    x = torch.sqrt(torch.clamp(1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], min=0)) / 2
    y = torch.sqrt(torch.clamp(1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], min=0)) / 2
    z = torch.sqrt(torch.clamp(1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2], min=0)) / 2
    x = torch.copysign(x, m[:, 2, 1] - m[:, 1, 2])
    y = torch.copysign(y, m[:, 0, 2] - m[:, 2, 0])
    z = torch.copysign(z, m[:, 1, 0] - m[:, 0, 1])
    return F.normalize(torch.stack([w, x, y, z], 1), dim=1)


def merge_plys(a, b, out):
    def rd(p):
        with open(p, "rb") as f:
            while f.readline().strip() != b"end_header":
                pass
            return np.fromfile(f, dtype="<f4").reshape(-1, len(PLY_NAMES))
    A, B = rd(a), rd(b)
    M = np.concatenate([A, B], 0)
    hdr = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(M)
    hdr += "".join(f"property float {k}\n" for k in PLY_NAMES) + "end_header\n"
    with open(out, "wb") as f:
        f.write(hdr.encode())
        M.astype(np.float32).tofile(f)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("colmap")
    ap.add_argument("priors", help="output of prep_priors.py (depth/, masks/); plane.npy for the sky's up axis")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=50_000, help="total schedule length")
    ap.add_argument("--stop-at", type=int, default=0, help="stop and checkpoint at this step (0: --steps)")
    ap.add_argument("--resume", help="checkpoint to continue from")
    ap.add_argument("--pseudo", nargs="*", default=[], help="Difix round dirs (cameras.json, fixed/, keep.json)")
    ap.add_argument("--pseudo-prob", type=float, default=0.3)
    ap.add_argument("--pseudo-weight", type=float, default=0.5)
    ap.add_argument("--cap-max", type=int, default=2_000_000)
    ap.add_argument("--init-ply", help="start from this trained splat (world units) instead of COLMAP points")
    ap.add_argument("--init-max", type=int, default=600_000, help="COLMAP points used to start")
    ap.add_argument("--refine-stop", type=int, default=25_000)
    ap.add_argument("--depth-w", type=float, nargs=2, default=[0.2, 0.01], help="start, end weight (log decay)")
    ap.add_argument("--normal-w", type=float, default=0.05, help="rendered normal vs rendered-depth normal")
    ap.add_argument("--normal-prior-w", type=float, default=0.02, help="rendered normal vs prior-depth normal")
    ap.add_argument("--normal-start", type=int, default=7000)
    ap.add_argument("--normal-every", type=int, default=2, help="normal terms on every n-th step (cost)")
    ap.add_argument("--flat-w", type=float, default=1.0, help="weight on mean shortest axis / scene scale")
    ap.add_argument("--sky-w", type=float, default=0.05, help="alpha -> 0 on sky pixels")
    ap.add_argument("--solid-w", type=float, default=0.01, help="alpha -> 1 on non-sky pixels")
    ap.add_argument("--opacity-reg", type=float, default=0.01)
    ap.add_argument("--scale-reg", type=float, default=0.01)
    ap.add_argument("--ssim-lambda", type=float, default=0.2)
    ap.add_argument("--holdout-every", type=int, default=8)
    ap.add_argument("--save-every", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-sky", action="store_true", help="ablation: black background, no sky model")
    ap.add_argument("--noise-lr", type=float, default=5e5)
    ap.add_argument("--lr-scale", type=float, default=1.0, help="multiplies all splat learning rates")
    ap.add_argument("--means-lr-scale", type=float, default=1.0, help="extra factor on the means learning rate")
    ap.add_argument("--sh-start", type=int, default=0, help="SH degree at step 0 (3 when starting from a trained splat)")
    ap.add_argument("--no-cc", action="store_true", help="ablation: no per-photo colour correction")
    a = ap.parse_args()
    stop = a.stop_at or a.steps

    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    # ---- photos
    ims = load_scene(os.path.join(a.colmap, "sparse", "0"))
    for im in ims:
        stem = im["name"].rsplit(".", 1)[0]
        im["path"] = os.path.join(a.colmap, "images", im["name"])
        im["depth"] = os.path.join(a.priors, "depth", stem + ".npy")
        im["mask"] = os.path.join(a.priors, "masks", stem + ".png")
    fit = json.load(open(os.path.join(a.priors, "depth_fit.json")))
    for im in ims:
        if not fit.get(im["name"], {}).get("ok"):
            im["depth"] = None
    hold = [i for k, i in enumerate(ims) if a.holdout_every and k % a.holdout_every == 0]
    train = [i for k, i in enumerate(ims) if not (a.holdout_every and k % a.holdout_every == 0)]
    centers = np.array([np.linalg.inv(i["viewmat"])[:3, 3] for i in ims])
    scene_scale = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1)
    print(f"photos {len(train)} train / {len(hold)} held out; scene scale {scene_scale:.2f}", flush=True)
    # Train in a normalised frame (world / S), so the standard 3DGS/MCMC hyperparameters
    # (noise, scale regulariser, learning rates) apply. Exported PLYs are in world units.
    # Same convention as gsplat's simple_trainer: median camera distance from the centre is 1.
    dists = np.linalg.norm(centers - centers.mean(0), axis=1)
    S = float(np.median(dists))
    for im in ims:
        im["viewmat"] = im["viewmat"].copy()
        im["viewmat"][:3, 3] /= S
    ext = float(dists.max() / S * 1.1)  # gsplat's scene_scale in the normalised frame
    print(f"normalised: 1 unit = {S:.3f} world units; extent {ext:.2f}", flush=True)
    reduce = 2  # prior resolution divisor (prep_priors default)
    plane = np.load(os.path.join(a.priors, "plane.npy"))

    pseudo = load_pseudo(a.pseudo)
    for v in pseudo:
        v["viewmat"] = v["viewmat"].copy()
        v["viewmat"][:3, 3] /= S
    print(f"pseudo-views: {len(pseudo)}", flush=True)

    # ---- splats, optimisers
    lrs = {"means": 1.6e-4 * ext * a.means_lr_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
           "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    lrs = {k: v * a.lr_scale for k, v in lrs.items()}
    if a.resume:
        ck = torch.load(a.resume, map_location=DEV, weights_only=False)
        P = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in ck["splats"].items()})
        start = ck["step"]
    elif a.init_ply:
        from splat_io import read_splat
        g = read_splat(a.init_ply)
        P = torch.nn.ParameterDict({
            "means": torch.nn.Parameter(torch.from_numpy(g["means"] / S).float()),
            "scales": torch.nn.Parameter(torch.from_numpy(g["scales"] - math.log(S)).float()),
            "quats": torch.nn.Parameter(torch.from_numpy(g["quats"]).float()),
            "opacities": torch.nn.Parameter(torch.from_numpy(g["opacities"]).float()),
            "sh0": torch.nn.Parameter(torch.from_numpy(g["sh0"]).float()[:, None].contiguous()),
            "shN": torch.nn.Parameter(torch.from_numpy(g["shN"]).float().contiguous()),
        }).to(DEV)
        start = 0
        print(f"init from {a.init_ply}: {len(g['means']):,} splats", flush=True)
    else:
        xyz, rgb = read_points3d(os.path.join(a.colmap, "sparse", "0", "points3D.txt"), a.init_max, rng)
        xyz = xyz / S
        d, _ = cKDTree(xyz).query(xyz, k=4)
        dist = np.sqrt((d[:, 1:] ** 2).mean(1)).clip(1e-4, None)
        N = len(xyz)
        sh = torch.zeros(N, 16, 3)
        sh[:, 0] = (torch.from_numpy(rgb) - 0.5) / C0
        P = torch.nn.ParameterDict({
            "means": torch.nn.Parameter(torch.from_numpy(xyz)),
            "scales": torch.nn.Parameter(torch.log(torch.from_numpy(dist * 0.1).float())[:, None].repeat(1, 3)),
            "quats": torch.nn.Parameter(torch.rand(N, 4)),
            "opacities": torch.nn.Parameter(torch.logit(torch.full((N,), 0.5))),
            "sh0": torch.nn.Parameter(sh[:, :1].contiguous()),
            "shN": torch.nn.Parameter(sh[:, 1:].contiguous()),
        }).to(DEV)
        start = 0
        print(f"init splats {N:,}", flush=True)
    opts = {k: torch.optim.Adam([{"params": P[k], "lr": lrs[k], "name": k}], eps=1e-15, fused=True) for k in P}
    sky = Sky(plane[:3]).to(DEV)
    cc = torch.zeros(len(ims), 3, 4, device=DEV)
    cc[:, :, :3] = torch.eye(3, device=DEV)
    cc = torch.nn.Parameter(cc)
    opt_sky = torch.optim.Adam(sky.parameters(), lr=1e-2)
    opt_cc = torch.optim.Adam([cc], lr=5e-4)
    strategy = MCMCStrategy(cap_max=max(a.cap_max, P["means"].shape[0]), refine_stop_iter=a.refine_stop, noise_lr=a.noise_lr)
    strategy.check_sanity(P, opts)
    sstate = strategy.initialize_state()
    if a.resume:
        for k in opts:
            opts[k].load_state_dict(ck["opts"][k])
        sky.load_state_dict(ck["sky"]); opt_sky.load_state_dict(ck["opt_sky"])
        with torch.no_grad():
            cc.copy_(ck["cc"])
        opt_cc.load_state_dict(ck["opt_cc"])
    name_to_idx = {im["name"]: k for k, im in enumerate(ims)}

    def means_lr(step):
        return lrs["means"] * 0.01 ** (step / a.steps)

    def depth_w(step):
        s, e = a.depth_w
        return s * (e / s) ** min(1.0, step / a.steps)

    def save(step):
        ck = {"step": step, "splats": {k: v.detach() for k, v in P.items()},
              "opts": {k: o.state_dict() for k, o in opts.items()}, "sky": sky.state_dict(),
              "opt_sky": opt_sky.state_dict(), "cc": cc.detach(), "opt_cc": opt_cc.state_dict(),
              "args": vars(a), "scene_scale": scene_scale}
        p = os.path.join(a.out, f"ckpt_{step:06d}.pt")
        torch.save(ck, p)
        n = export(P, os.path.join(a.out, f"splat_{step:06d}.ply"), S=S)
        torch.save(sky.state_dict(), os.path.join(a.out, f"sky_{step:06d}.pt"))
        print(f"saved {p} ({n:,} splats in PLY)", flush=True)

    real_it = forever(train, a.workers)
    ps_it = None
    if pseudo:
        class PS(torch.utils.data.Dataset):
            def __len__(self): return len(pseudo)
            def __getitem__(self, i):
                return i, torch.from_numpy(np.asarray(Image.open(pseudo[i]["path"]).convert("RGB")).copy())

        def ps_forever():
            while True:
                for x in torch.utils.data.DataLoader(PS(), batch_size=None, shuffle=True, num_workers=2):
                    yield x
        ps_it = ps_forever()

    log = open(os.path.join(a.out, "train.log"), "a")
    t0 = time.time()
    hist = {}
    for step in range(start, stop):
        deg = min(3, max(a.sh_start, step // 1000))
        use_ps = ps_it is not None and random.random() < a.pseudo_prob
        losses = {}
        if use_ps:
            i, img = next(ps_it)
            v = pseudo[i]
            gt = img.to(DEV, non_blocking=True).float() / 255
            H, W = gt.shape[:2]
            rgb, alpha, depth, _ = render(P, v["viewmat"], v["K"], W, H, deg)
            bg = sky(ray_dirs(v["viewmat"], v["K"], W, H)).detach()  # sky learns from photos' sky pixels only
            pred = rgb + (1 - alpha[..., None]) * bg
            l1 = (pred - gt).abs().mean()
            ss = fused_ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], padding="valid")
            loss = a.pseudo_weight * ((1 - a.ssim_lambda) * l1 + a.ssim_lambda * (1 - ss))
            losses["pseudo"] = loss.item()
            cidx = None
        else:
            b = next(real_it)
            v = train[b["idx"]]
            cidx = name_to_idx[v["name"]]
            gt = b["rgb"].to(DEV, non_blocking=True).float() / 255
            H, W = gt.shape[:2]
            want_n = step >= a.normal_start and step % a.normal_every == 0
            rgb, alpha, depth, nrm = render(P, v["viewmat"], v["K"], W, H, deg, with_normals=want_n)
            h, w = H // reduce, W // reduce
            lab = b["mask"].to(DEV) if "mask" in b else torch.zeros(h, w, dtype=torch.uint8, device=DEV)
            lab_full = F.interpolate(lab[None, None].float(), (H, W), mode="nearest")[0, 0]
            bg = sky(ray_dirs(v["viewmat"], v["K"], W, H))
            bg = torch.where((lab_full == 1)[..., None], bg, bg.detach())  # only sky pixels teach the sky
            if a.no_sky:
                bg = torch.zeros_like(bg)
            pred = rgb + (1 - alpha[..., None]) * bg
            if not a.no_cc:
                pred = apply_cc(pred, cc[cidx])
            trans = (lab_full == 2)[..., None]
            pred_m = torch.where(trans, gt, pred)
            l1 = (pred_m - gt).abs().mean()
            ss = fused_ssim(pred_m.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], padding="valid")
            loss = (1 - a.ssim_lambda) * l1 + a.ssim_lambda * (1 - ss)
            losses["photo"] = loss.item()

            # reduced-resolution maps for the priors
            al = F.avg_pool2d(alpha[None, None], reduce)[0, 0][:h, :w]
            sky_m = lab[:al.shape[0], :al.shape[1]] == 1
            scene_m = lab[:al.shape[0], :al.shape[1]] == 0
            l_alpha = a.sky_w * (al[sky_m].mean() if sky_m.any() else al.sum() * 0) + \
                a.solid_w * ((1 - al[scene_m]).mean() if scene_m.any() else al.sum() * 0)
            loss = loss + l_alpha
            losses["alpha"] = l_alpha.item()
            Kr = torch.as_tensor(v["K"], device=DEV, dtype=torch.float32).clone()
            Kr[:2] /= reduce
            dr = F.avg_pool2d((depth * alpha)[None, None], reduce)[0, 0][:h, :w] / al.clamp_min(1e-4)
            if "inv" in b:
                inv_p = b["inv"].to(DEV)[:dr.shape[0], :dr.shape[1]] * S
                ok = (inv_p > 0) & scene_m & (al.detach() > 0.5)
                if ok.sum() > 100:
                    inv_r = 1 / dr.clamp_min(0.02)
                    med = inv_p[ok].median()
                    l_d = ((inv_r[ok] - inv_p[ok]).abs() / med).mean()
                    loss = loss + depth_w(step) * l_d
                    losses["depth"] = l_d.item()
            if nrm is not None:
                nr = F.normalize(F.avg_pool2d(nrm.permute(2, 0, 1)[None], reduce)[0].permute(1, 2, 0)[:h, :w], dim=-1)
                nd = depth_to_normals(dr.detach(), Kr)
                okn = scene_m & (al.detach() > 0.5)
                okn[0, :] = okn[-1, :] = False
                okn[:, 0] = okn[:, -1] = False
                l_n = (1 - (nr * nd).sum(-1))[okn].mean()
                loss = loss + a.normal_w * l_n
                losses["normal"] = l_n.item()
                if "inv" in b:
                    inv_p = b["inv"].to(DEV)[:h, :w] * S
                    okp = okn & (inv_p > 0)
                    if okp.sum() > 100:
                        npr = depth_to_normals(1 / inv_p.clamp_min(1e-4), Kr)
                        l_np = (1 - (nr * npr).sum(-1))[okp].mean()
                        loss = loss + a.normal_prior_w * l_np
                        losses["normal_prior"] = l_np.item()
                l_flat = torch.exp(P["scales"]).min(1).values.mean() / ext
                loss = loss + a.flat_w * l_flat
            loss = loss + 1e-3 * ((cc[cidx, :, :3] - torch.eye(3, device=DEV)) ** 2).sum()

        loss = loss + a.opacity_reg * torch.sigmoid(P["opacities"]).mean() + \
            a.scale_reg * torch.exp(P["scales"]).mean()
        loss.backward()
        for g in opts["means"].param_groups:
            g["lr"] = means_lr(step)
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        opt_sky.step(); opt_sky.zero_grad(set_to_none=True)
        if cidx is not None:
            opt_cc.step()
        opt_cc.zero_grad(set_to_none=True)
        strategy.step_post_backward(P, opts, sstate, step, {}, lr=means_lr(step))

        for k, x in losses.items():
            hist.setdefault(k, []).append(x)
        done = step + 1
        if done % 500 == 0 or done == stop:
            el = time.time() - t0
            rate = el / (done - start)
            msg = (f"step {done}/{a.steps}  splats {P['means'].shape[0]:,}  "
                   + "  ".join(f"{k} {np.mean(x[-300:]):.4f}" for k, x in hist.items())
                   + f"  {rate:.3f}s/step  eta(stop) {rate * (stop - done) / 60:.1f} min")
            print(msg, flush=True)
            log.write(msg + "\n"); log.flush()
        if done % a.save_every == 0 and done != stop:
            save(done)
    save(stop)

    # ---- quick held-out evaluation
    res = evaluate(P, sky, hold, reduce)
    print(f"held-out photos: PSNR (colour fit) all {res['psnr_all']:.2f}, non-sky {res['psnr_nonsky']:.2f}", flush=True)
    json.dump(res, open(os.path.join(a.out, f"eval_{stop:06d}.json"), "w"), indent=1)


@torch.no_grad()
def evaluate(P, sky, hold, reduce, deg=3):
    pa, pn = [], []
    for im in hold:
        gt = torch.from_numpy(np.asarray(Image.open(im["path"]).convert("RGB").reduce(2)).copy()).to(DEV).float() / 255
        H, W = gt.shape[:2]
        K = im["K"].copy(); K[:2] /= 2
        rgb, alpha, _, _ = render(P, im["viewmat"], K, W, H, deg)
        pred = rgb
        if sky is not None:
            pred = rgb + (1 - alpha[..., None]) * sky(ray_dirs(im["viewmat"], K, W, H))
        pred = pred.clamp(0, 1)
        lab = np.asarray(Image.open(im["mask"])) if os.path.exists(im["mask"]) else np.zeros((H, W), np.uint8)
        lab = torch.from_numpy(lab.copy()).to(DEV)
        lab = F.interpolate(lab[None, None].float(), (H, W), mode="nearest")[0, 0]
        scene = lab == 0
        pa.append(psnr(apply_cc(pred, fit_affine(pred, gt)).clamp(0, 1), gt))
        cn = fit_affine(pred, gt, scene)
        pn.append(psnr(apply_cc(pred, cn).clamp(0, 1), gt, scene[..., None].expand(-1, -1, 3)))
    return {"psnr_all": float(np.mean(pa)), "psnr_nonsky": float(np.mean(pn)), "n": len(hold)}


if __name__ == "__main__":
    main()
