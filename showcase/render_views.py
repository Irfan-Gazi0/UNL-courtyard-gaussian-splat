"""Render a plain video of the best splat only: full frame, no text or marks.

Usage: render_views.py preview OUT.jpg | video OUT.mp4
Camera moves are in shots_views.json: "from" and "to" are poses [u, v, h, yaw, pitch].
"""
import json, os, subprocess, sys
import numpy as np
from PIL import Image
from render_video import NEW, load, pose, render, viewmat

W, H, FPS, HFOV = 1920, 1080, 30, 75.0


def frame(g, shot, t):
    return render(g, viewmat(*pose(shot, t)), W, H, HFOV)


if __name__ == "__main__":
    mode, out = sys.argv[1:3]
    shots = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "shots_views.json")))
    g = load(NEW)
    if mode == "preview":
        rows = [np.concatenate([np.asarray(Image.fromarray(frame(g, s, t)).resize((800, 450), Image.LANCZOS))
                                for t in (0, .5, 1)], 1) for s in shots]
        Image.fromarray(np.concatenate(rows)).save(out, quality=88)
    else:
        p = subprocess.Popen(["/usr/bin/ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                              "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "18",
                              "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
                             stdin=subprocess.PIPE)
        for j, s in enumerate(shots):
            n = int(s["seconds"] * FPS)
            for i in range(n):
                k = min(1, (i + 1) / 10, (n - i) / 10)  # short fade at each cut
                p.stdin.write((frame(g, s, i / (n - 1)) * k).astype(np.uint8).tobytes())
            print("shot done:", j, flush=True)
        p.stdin.close()
        sys.exit(p.wait())
