"""Read COLMAP text-format cameras.txt / images.txt (poses only; 2D points skipped)."""
import os
import numpy as np


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def read_cameras(path):
    cams = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        cid, model, w, h = int(p[0]), p[1], int(p[2]), int(p[3])
        prm = [float(v) for v in p[4:]]
        if model == "PINHOLE":
            fx, fy, cx, cy = prm
        elif model in ("SIMPLE_PINHOLE",):
            fx = fy = prm[0]; cx, cy = prm[1:3]
        else:
            raise ValueError(f"camera {cid}: model {model} not supported (undistort first)")
        cams[cid] = dict(width=w, height=h, K=np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]))
    return cams


def read_images(path):
    """Returns list of dicts: name, camera_id, viewmat (4x4 world-to-camera, OpenCV)."""
    out = []
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                break
            if line.startswith("#") or not line.strip():
                continue
            p = line.split()
            q = np.array([float(v) for v in p[1:5]])
            t = np.array([float(v) for v in p[5:8]])
            vm = np.eye(4)
            vm[:3, :3] = qvec2rotmat(q)
            vm[:3, 3] = t
            out.append(dict(image_id=int(p[0]), camera_id=int(p[8]), name=" ".join(p[9:]), viewmat=vm))
            f.readline()  # 2D points line
    return out


def load_scene(sparse_dir):
    cams = read_cameras(os.path.join(sparse_dir, "cameras.txt"))
    ims = read_images(os.path.join(sparse_dir, "images.txt"))
    for im in ims:
        im.update(cams[im["camera_id"]])
    return sorted(ims, key=lambda d: d["name"])
