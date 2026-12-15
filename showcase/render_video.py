"""Render the same camera path through the old splat and the best splat, side by side.

Usage: render_video.py preview OUT.jpg     contact sheet, 4 frames per shot
       render_video.py video OUT.mp4       full video
Shots are in shots.json: "before" and "after" are [headline, reason] captions, "from" and "to" are
camera poses [u, v, h, yaw, pitch].
"""
import json, math, os, subprocess, sys
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
from gsplat import rasterization

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT + "/retrain_priors/scripts")
from splat_io import read_splat

OLD = ROOT + "/clean_20261207-163024/step-000050000.ckpt/splat.ply"
NEW = ROOT + "/retrain_priors/output/splat_retrained_full_with_sky.ply"
W, H, FPS, HFOV = 960, 1080, 30, 62.0
pl = np.load(ROOT + "/retrain_priors/data/plane.npy")
UP, P0 = pl[:3] / np.linalg.norm(pl[:3]), pl[3:]
# floor basis: (u, v) metres-like scene units on the floor, h above it
_a = np.eye(3)[np.argmin(np.abs(UP))]
E1 = _a - (_a @ UP) * UP; E1 /= np.linalg.norm(E1)
E2 = np.cross(UP, E1)


def to_uvh(p):
    d = np.asarray(p) - P0
    return np.stack([d @ E1, d @ E2, d @ UP], -1)


def viewmat(u, v, h, yaw, pitch):
    """yaw in degrees from E1 towards E2, pitch in degrees (negative looks down)."""
    y, p = math.radians(yaw), math.radians(pitch)
    f = math.cos(p) * (math.cos(y) * E1 + math.sin(y) * E2) + math.sin(p) * UP
    r = np.cross(-UP, f); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f]); eye = P0 + u * E1 + v * E2 + h * UP
    vm = np.eye(4); vm[:3, :3] = R; vm[:3, 3] = -R @ eye
    return vm


def load(path):
    s = read_splat(path)
    t = lambda x: torch.tensor(x, device="cuda")
    return (t(s["means"]), t(s["quats"]), torch.exp(t(s["scales"])), torch.sigmoid(t(s["opacities"])),
            torch.cat([t(s["sh0"])[:, None], t(s["shN"])], 1))


@torch.no_grad()
def render(g, vm, w=W, h=H, hfov=HFOV):
    f = (w / 2) / math.tan(math.radians(hfov) / 2)
    K = torch.tensor([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], device="cuda", dtype=torch.float32)
    rgb, _, _ = rasterization(*g, torch.tensor(vm, device="cuda", dtype=torch.float32)[None], K[None],
                              w, h, sh_degree=3, near_plane=0.05, far_plane=1e4)
    return (rgb[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)


def pose(shot, t):
    """Eased interpolation between the first and last pose [u, v, h, yaw, pitch]."""
    t = t * t * (3 - 2 * t)
    a, b = np.array(shot["from"], float), np.array(shot["to"], float)
    return a + (b - a) * t


def font(n):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", n)


def frame(old, new, shot, t):
    vm = viewmat(*pose(shot, t))
    im = Image.fromarray(np.concatenate([render(old, vm), render(new, vm)], 1))
    d = ImageDraw.Draw(im, "RGBA")
    d.line([(W, 0), (W, H)], fill=(255, 255, 255, 255), width=4)
    for x, s in ((W // 2, "Before"), (W + W // 2, "After")):
        d.rounded_rectangle([x - 110, 30, x + 110, 94], 14, fill=(0, 0, 0, 150))
        d.text((x, 62), s, font=font(36), fill="white", anchor="mm")
    # bottom captions: what is wrong on the left, what fixed it on the right
    for x, key, col in ((0, "before", (255, 120, 100)), (W, "after", (120, 225, 140))):
        head, why = shot[key]
        if shot.get("neutral"):
            col = "white"
        d.rounded_rectangle([x + 40, H - 150, x + W - 40, H - 34], 14, fill=(0, 0, 0, 185))
        d.text((x + W // 2, H - 114), head, font=font(34), fill=col, anchor="mm")
        d.text((x + W // 2, H - 66), why, font=font(25), fill="white", anchor="mm")
    return im


if __name__ == "__main__":
    mode, out = sys.argv[1:3]
    shots = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "shots.json")))
    old, new = load(OLD), load(NEW)
    if mode == "preview":
        rows = []
        for s in shots:
            rows.append(np.concatenate([np.asarray(frame(old, new, s, t).resize((640, 360))) for t in (0, .33, .67, 1)], 1))
        Image.fromarray(np.concatenate(rows)).save(out, quality=88)
    else:
        p = subprocess.Popen(["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", f"{2*W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18",
                              "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
                             stdin=subprocess.PIPE)
        for s in shots:
            n = int(s["seconds"] * FPS)
            for i in range(n):
                im = frame(old, new, s, i / (n - 1))
                k = min(1, (i + 1) / 10, (n - i) / 10)  # short fade at each cut
                p.stdin.write((np.asarray(im) * k).astype(np.uint8).tobytes())
            print("shot done:", s["before"][0], flush=True)
        p.stdin.close()
        sys.exit(p.wait())
