"""Protect fixed calibration inputs while satisfying the #16 B and C constraints."""
import numpy as np

from guard_b import TOL, constrained_keys

METHODS = ("guard", "mixed", "near", "far", "hard", "shuffled")
PENALTY = 8.0
SEED = 173


def normalize(rows, width):
    a = np.asarray(rows, dtype=np.float64)
    if a.ndim != 2 or not a.size or a.shape[1] != width or not np.isfinite(a).all():
        raise ValueError("invalid calibration rows")
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ValueError("empty calibration direction")
    return a / norms


def protections(key, b, x, near, far):
    """Minimize distance to the native key plus a fixed penalty on calibration response.

    The #16 guard is the closest feasible key. Further displacements must be
    orthogonal to the B rows and to x. Solve the ridge problem in row space,
    so the largest matrix inverted has as many rows as calibration tokens.
    """
    base = constrained_keys(key, b, x)[0]["guard"]
    near, far = (normalize(z, base.size) for z in (near, far))
    all_rows = np.vstack((near, far))
    _, s, vh = np.linalg.svd(np.vstack((b, x)), full_matrices=False)
    span = vh[s > s[0] * TOL]

    def ridge(a):
        z = a - (a @ span.T) @ span
        coeff = np.linalg.solve(z @ z.T + np.eye(len(a)) / PENALTY, a @ base)
        return base - z.T @ coeff

    # A common permutation preserves the Gram matrix and row count but breaks
    # the association of each calibration feature with its real MLP coordinate.
    perm = np.random.default_rng(SEED).permutation(base.size)
    hard, rank = constrained_keys(key, np.vstack((b, all_rows)), x)
    keys = dict(guard=base, mixed=ridge(all_rows), near=ridge(near), far=ridge(far),
                hard=hard["guard"], shuffled=ridge(all_rows[:, perm]))
    stats = {name: {group: float(np.linalg.norm(a @ vec) ** 2)
                    for group, a in (("near", near), ("far", far))}
             for name, vec in keys.items()}
    return keys, dict(rank=rank, energy=stats)
