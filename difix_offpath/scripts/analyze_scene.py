"""Find the ground plane, up axis and open floor area of a splat scene."""
import sys
import numpy as np
from splat_io import read_splat

s = read_splat(sys.argv[1])
xyz = s["means"].astype(np.float64)
op = 1 / (1 + np.exp(-s["opacities"]))
sc = np.exp(s["scales"]).max(1)
m = (op > 0.5) & (sc < np.percentile(sc, 90))
lo, hi = np.percentile(xyz[m], [2, 98], axis=0)
m &= ((xyz > lo) & (xyz < hi)).all(1)
p = xyz[m]
print("N", len(xyz), "solid", len(p))
print("extent 2-98%:", lo.round(2), hi.round(2))
print("centroid", p.mean(0).round(3), "median", np.median(p, 0).round(3))
ev, evec = np.linalg.eigh(np.cov(p.T))
print("PCA eigvals", ev.round(3))
print("PCA axes (cols)\n", evec.round(3))

# RANSAC for the dominant plane
rng = np.random.default_rng(0)
sub = p[rng.choice(len(p), min(300000, len(p)), replace=False)]
diag = np.linalg.norm(hi - lo)
thr = diag * 0.004
best = (0, None)
for _ in range(400):
    a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
    n = np.cross(b - a, c - a)
    if np.linalg.norm(n) < 1e-9:
        continue
    n /= np.linalg.norm(n)
    inl = np.abs((sub - a) @ n) < thr
    if inl.sum() > best[0]:
        best = (inl.sum(), (n, a))
n, a = best[1]
d = (p - a) @ n
if (d > 0).mean() < 0.5:
    n, d = -n, -d
print(f"plane normal {n.round(4)} inlier frac {best[0] / len(sub):.3f}")
print("height above plane pct [1,5,25,50,75,95,99]:", np.percentile(d, [1, 5, 25, 50, 75, 95, 99]).round(3))
np.save(sys.argv[2], np.concatenate([n, a]))
