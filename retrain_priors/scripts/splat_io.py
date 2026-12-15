"""Read a 3DGS PLY into numpy arrays (read-only)."""
import numpy as np


def read_splat(path):
    with open(path, "rb") as f:
        header = []
        while True:
            line = f.readline()
            header.append(line)
            if line.strip() == b"end_header":
                break
        names = [l.split()[-1].decode() for l in header if l.startswith(b"property")]
        count = next(int(l.split()[-1]) for l in header if l.startswith(b"element vertex"))
        data = np.fromfile(f, dtype=[(n, "<f4") for n in names], count=count)
    rest = sorted((n for n in names if n.startswith("f_rest_")), key=lambda s: int(s.split("_")[-1]))
    out = {
        "means": np.stack([data[k] for k in "xyz"], 1),
        "scales": np.stack([data[f"scale_{i}"] for i in range(3)], 1),  # log scale
        "quats": np.stack([data[f"rot_{i}"] for i in range(4)], 1),  # wxyz
        "opacities": data["opacity"],  # logit
        "sh0": np.stack([data[f"f_dc_{i}"] for i in range(3)], 1),
    }
    if rest:
        r = np.stack([data[n] for n in rest], 1)  # (N, 3*K) channel-major
        out["shN"] = r.reshape(len(data), 3, -1).transpose(0, 2, 1)  # (N, K, 3)
    return out
