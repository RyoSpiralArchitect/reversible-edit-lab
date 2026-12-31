"""Independent comparisons for the compact first-layer reconstruction diagnostic."""
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reconstruct_first as f
from audit_native_history import same
from reuse_tools import check


def norm(v):
    size = float(np.linalg.norm(v))
    check(math.isfinite(size) and size > 0, "missing reference signal")
    return size


def compare(x, a, b, r, estimated, base):
    """Compare local action, ideal outer products and the rounded A-only layer separately."""
    u, v = a
    key, value = b
    check(u.shape == key.shape == x.shape and v.shape == value.shape == r.shape == estimated.shape
          and len(x.shape) == len(v.shape) == 1 and base.shape == (len(x), len(v))
          and base.dtype == np.float32 and u.dtype == v.dtype == key.dtype == value.dtype == r.dtype == estimated.dtype
          and all(np.isfinite(t).all() for t in (u, v, base, estimated)), "factor layout")
    g, local, replay = f.infer(x, key, value, r)
    check(same(estimated, replay), "changed estimate")
    actual = (x @ u) * v.astype(float)
    check(same((actual + g * value.astype(float)).astype(r.dtype), r), "original sum")
    real = np.outer(u.astype(float), v.astype(float))
    reconstructed = np.outer(key.astype(float), estimated.astype(float))
    error = float(np.linalg.norm(real - reconstructed)) / norm(real)
    unit = key.astype(float) / norm(key.astype(float))
    left = u.astype(float)
    lower = float(np.linalg.norm(left - (left @ unit)*unit)) / norm(left) if not same(key, u) else 0.
    before, after = [base + z.astype(r.dtype).astype(np.float32) for z in (real, reconstructed)]
    check(np.isfinite(before).all() and np.isfinite(after).all(), "non-finite layer")
    return dict(local_error=float(np.linalg.norm(local - actual)) / norm(actual),
                matrix_error=error, lower_bound=lower, au=sha256(u.tobytes()).hexdigest(),
                av=sha256(v.tobytes()).hexdigest(), same_u=same(u, key), same_v=same(v, estimated),
                same_state=same(before, after), unequal=int(np.count_nonzero(before != after)),
                max_abs=float(np.abs(before.astype(float)-after).max()))
