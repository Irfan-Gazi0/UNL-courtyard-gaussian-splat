"""Variant of render_video.py: Helvetica-style font, captions without a box, and circles that point at
the area each caption talks about.

Usage: render_video_marked.py preview OUT.jpg | video OUT.mp4
Font: set FONT=/path/to/HelveticaNeue-Bold.otf to use the real Helvetica Neue Bold. The default is
Nimbus Sans Bold, the free Helvetica clone. For a .ttc collection, also set FONT_INDEX.
"""
import json, math, os, subprocess, sys
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from gsplat import rasterization
from render_video import FPS, H, HFOV, NEW, OLD, W, load, pose, render, viewmat

HERE = os.path.dirname(os.path.abspath(__file__))
FONT = os.environ.get("FONT", "/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf")
FONT_INDEX = int(os.environ.get("FONT_INDEX", 0))
RED, GREEN = (255, 120, 100), (120, 225, 140)
F = (W / 2) / math.tan(math.radians(HFOV) / 2)

# Shot index -> time window in seconds, and ellipses (cx, cy, rx, ry) in pixels of one half, as seen
# at shot fraction "at". Each ellipse is pinned to the surface under "pin" (default: its centre).
MARKS = {
    1: dict(start=6.0, end=9.6, at=.8, ellipses=[dict(e=(838, 300, 112, 80), pin=(800, 320))]),
    2: dict(start=8.2, end=12.4, at=.8, ellipses=[dict(e=(595, 385, 200, 125)), dict(e=(185, 300, 165, 215))]),
    3: dict(start=4.5, end=8.8, at=.8, ellipses=[dict(e=(185, 310, 178, 62), pin=(220, 330)),
                                                 dict(e=(485, 365, 108, 55), pin=(485, 350))]),
    4: dict(start=4.5, end=8.8, at=.8, ellipses=[dict(e=(125, 550, 118, 85), pin=(150, 590)),
                                                 dict(e=(600, 385, 195, 75), pin=(600, 445))]),
    5: dict(start=0.8, end=4.6, at=.3, ellipses=[dict(e=(775, 305, 172, 125))]),
}


def font(n):
    return ImageFont.truetype(FONT, n, index=FONT_INDEX)


@torch.no_grad()
def pin_marks(g, shots):
    """Unproject every pin pixel to a world point with the depth of the new splat."""
    K = torch.tensor([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]], device="cuda", dtype=torch.float32)
    for i, m in MARKS.items():
        vm = viewmat(*pose(shots[i], m["at"]))
        dep, _, _ = rasterization(*g, torch.tensor(vm, device="cuda", dtype=torch.float32)[None], K[None],
                                  W, H, sh_degree=3, near_plane=0.05, far_plane=1e4, render_mode="RGB+ED")
        dep = dep[0, ..., 3].cpu().numpy()
        for k in m["ellipses"]:
            x, y = k.get("pin", k["e"][:2])
            z = float(np.median(dep[y - 6:y + 7, x - 6:x + 7]))
            cam = np.array([(x - W / 2) / F * z, (y - H / 2) / F * z, z, 1])
            k["world"], k["z"], k["pin"] = np.linalg.inv(vm) @ cam, z, (x, y)
            print(f"shot {i} pin {x, y} depth {z:.2f}", flush=True)


def ellipse_layer(shot_i, vm, sec, col):
    """Transparent W x H layer with the circles of this shot, or None outside their time window."""
    m = MARKS.get(shot_i)
    if not m or not m["start"] <= sec <= m["end"]:
        return None
    draw_on = min(1, (sec - m["start"]) / 0.6)
    draw_on = 1 - (1 - draw_on) ** 3
    alpha = min(1, (m["end"] - sec) / 0.4)
    S = 2  # supersampling for smooth strokes
    im = Image.new("RGBA", (W * S, H * S), col + (0,))
    halo = Image.new("L", im.size, 0); line = Image.new("L", im.size, 0)
    for k in m["ellipses"]:
        c = vm @ k["world"]
        s = k["z"] / c[2]
        cx0, cy0, rx, ry = k["e"]
        cx = F * c[0] / c[2] + W / 2 + (cx0 - k["pin"][0]) * s
        cy = F * c[1] / c[2] + H / 2 + (cy0 - k["pin"][1]) * s
        a = np.radians(-120 + np.linspace(0, 360 * draw_on, max(2, int(240 * draw_on))))
        pts = [(S * (cx + rx * s * math.cos(t)), S * (cy + ry * s * math.sin(t))) for t in a]
        for layer, wd in ((halo, 11), (line, 6)):
            d = ImageDraw.Draw(layer)
            d.line(pts, fill=255, width=wd * S, joint="curve")
            for p in (pts[0], pts[-1]):
                r = wd * S / 2
                d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=255)
    h = np.asarray(halo.resize((W, H), Image.LANCZOS)) / 255.0 * 0.55 * alpha
    l = np.asarray(line.resize((W, H), Image.LANCZOS)) / 255.0 * alpha
    a = l + h * (1 - l)
    rgb = np.asarray(col)[None, None] * (l / np.maximum(a, 1e-6))[..., None]
    return Image.fromarray(np.concatenate([rgb, a[..., None] * 255], -1).astype(np.uint8), "RGBA")


_captions = {}


def caption_layer(shot_i, shot):
    """Bottom captions with a soft shadow in place of a box. Cached, since they are fixed per shot."""
    if shot_i in _captions:
        return _captions[shot_i]
    items = []
    for x, key, col in ((0, "before", RED), (W, "after", GREEN)):
        head, why = shot[key]
        items += [((x + W // 2, H - 114), head, font(42), "white" if shot.get("neutral") else col),
                  ((x + W // 2, H - 66), why, font(30), "white")]
    shadow = Image.new("L", (2 * W, H), 0); d = ImageDraw.Draw(shadow)
    for p, s, f, _ in items:
        assert f.getlength(s) < W - 40, s
        d.text((p[0], p[1] + 2), s, font=f, fill=255, anchor="mm", stroke_width=4)
    shadow = shadow.filter(ImageFilter.GaussianBlur(5)).point(lambda v: min(225, int(v * 1.25)))
    out = Image.new("RGBA", (2 * W, H), (0, 0, 0, 0)); out.putalpha(shadow)
    d = ImageDraw.Draw(out)
    for p, s, f, col in items:
        d.text(p, s, font=f, fill=col, anchor="mm", stroke_width=1, stroke_fill=(0, 0, 0, 255))
    _captions[shot_i] = out
    return out


def frame(old, new, shot_i, shot, t):
    vm = viewmat(*pose(shot, t))
    im = Image.fromarray(np.concatenate([render(old, vm), render(new, vm)], 1)).convert("RGBA")
    for x, col in ((0, RED), (W, GREEN)):
        layer = ellipse_layer(shot_i, vm, t * shot["seconds"], col)
        if layer:
            im.alpha_composite(layer, (x, 0))
    im.alpha_composite(caption_layer(shot_i, shot))
    im = im.convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    d.line([(W, 0), (W, H)], fill=(255, 255, 255, 255), width=4)
    for x, s in ((W // 2, "Before"), (W + W // 2, "After")):
        d.rounded_rectangle([x - 110, 30, x + 110, 94], 14, fill=(0, 0, 0, 150))
        d.text((x, 62), s, font=font(40), fill="white", anchor="mm")
    return im


if __name__ == "__main__":
    mode, out = sys.argv[1:3]
    shots = json.load(open(HERE + "/shots.json"))
    old, new = load(OLD), load(NEW)
    pin_marks(new, shots)
    if mode == "preview":
        rows = []
        for i, s in enumerate(shots):
            m = MARKS.get(i, dict(start=2, end=7))
            ts = [(m["start"] + 0.7) / s["seconds"], (m["end"] - 0.45) / s["seconds"]]
            rows.append(np.concatenate([np.asarray(frame(old, new, i, s, t).resize((1280, 720), Image.LANCZOS)) for t in ts], 1))
        Image.fromarray(np.concatenate(rows)).save(out, quality=90)
    else:
        p = subprocess.Popen(["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", f"{2*W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18",
                              "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
                             stdin=subprocess.PIPE)
        for j, s in enumerate(shots):
            n = int(s["seconds"] * FPS)
            for i in range(n):
                im = frame(old, new, j, s, i / (n - 1))
                k = min(1, (i + 1) / 10, (n - i) / 10)  # short fade at each cut
                p.stdin.write((np.asarray(im) * k).astype(np.uint8).tobytes())
            print("shot done:", s["before"][0], flush=True)
        p.stdin.close()
        sys.exit(p.wait())
