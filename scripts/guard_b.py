"""One constrained input-side rewrite of a single rank-one GPT-2 C update."""
import numpy as np

METHODS = ("native", "half", "null_b", "guard", "decoy", "minimum", "norm")
TOL = 1e-10


def constrained_keys(key, protected, subject):
    """For delta = key @ value.T, null every protected row and preserve C's scalar.

    All inputs are pre-C activations except the editor's original key. There is
    no access to targets, generated outputs, scores or paraphrases here.
    """
    k, b, x = [np.asarray(a, dtype=np.float64) for a in (key, protected, subject)]
    if (k.ndim != 1 or x.shape != k.shape or b.ndim != 2 or not b.size or b.shape[1] != len(k)
            or not all(np.isfinite(a).all() for a in (k, b, x))):
        raise ValueError("invalid input rows")
    _, s, vh = np.linalg.svd(b, full_matrices=False)
    q = vh[s > TOL * s[0]]
    if not len(q) or not np.linalg.norm(k):
        raise ValueError("empty protected span or zero key")

    def free(v):
        return v - q.T @ (q @ v)

    f, z = free(k), free(x)
    if np.linalg.norm(z) <= TOL * np.linalg.norm(x):
        raise ValueError("C subject has no independent direction")
    # The affine constraint in the null space is z.T @ key' == x.T @ key.
    response = x @ k
    restore = z / (z @ z)
    return dict(null_b=f, guard=f + restore * (response - x @ f),
                minimum=restore * response), len(q)


def variants(key, b, subject, decoy):
    """One shared design for each edited layer, with all controls mandatory."""
    k = np.asarray(key, dtype=np.float64)
    projected, rank = constrained_keys(k, b, subject)
    control, control_rank = constrained_keys(k, decoy, subject)
    ratio = np.linalg.norm(projected["guard"]) / np.linalg.norm(k)
    keys = dict(native=k, half=k * 0.5, **projected, decoy=control["guard"], norm=k * ratio)
    return {name: keys[name] for name in METHODS}, dict(b_rank=rank, decoy_rank=control_rank)
