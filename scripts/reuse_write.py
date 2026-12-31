"""One clean activation batch, followed by rank-one algebra on archived factors.

All arrays use GPT-2 Conv1D orientation. No model scores or old evaluation rows
enter the writer. Input rows come from the restored checkpoint.
"""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bc_plan as bc
from guard_b import TOL, constrained_keys
from knowledge_guard import PENALTY, normalize
from reuse_tools import capture, check, previous, read, subject_prompt

# B context, C context, protect C from B, restrict writes to subjects, minimum norm.
RULES = dict(cached=(False, False, False, False, False),
             carry_B=(True, False, False, False, False),
             carry_BC=(True, True, False, False, False),
             separate=(True, True, True, False, False),
             subjects=(True, True, True, True, False),
             compact=(True, True, True, True, True),
             compact_B=(True, False, True, True, True))


def activations(reader, torch, names, requests):
    """Bundle both direct inputs and public anchor rows in one causal pass."""
    check(set(requests) == {"B", "C"}, "unexpected prompts")
    prompts = []
    for key in "BC":
        r = requests[key]
        seq, i = subject_prompt(reader.tok, r["prompt"], r["subject"])
        answer = reader.tok.encode(r["target_new"]["str"], add_special_tokens=False)
        check(len(answer) == 1, "expected one-token target")
        prompts.append((seq + answer, i))
    bank = read(previous.CALIBRATION)
    prompts += [(reader.tok.encode(q, add_special_tokens=False), None)
                for q in bank["geo"] + bank["lang"] + bank["far"]]
    inputs = capture(reader, torch, names, prompts)
    return {n: (b, prompts[0][1], c, prompts[1][1], np.vstack(rest[:12]), np.vstack(rest[12:]))
            for n, (b, c, *rest) in inputs.items()}


def key_for(key, x, avoid, near, far, minimum):
    """Solve a quadratic with one response and zero or more null constraints."""
    if avoid is None:
        return bc.protect_b(key, x, near, far)
    options, _ = constrained_keys(key, avoid, x)
    start = options["minimum" if minimum else "guard"]
    _, s, vh = np.linalg.svd(np.vstack((avoid, x)), full_matrices=False)
    span = vh[s > s[0] * TOL]
    rows = normalize(np.vstack((near, far)), len(key))
    z = rows - (rows @ span.T) @ span
    return start - z.T @ np.linalg.solve(z @ z.T + np.eye(len(z)) / PENALTY, rows @ start)


def shifted(pair, x, extra):
    """Fold a missing local contribution into the output factor."""
    u, v = pair
    gain = x @ u[:, 0]
    check(abs(gain) > 1e-10, "no subject response")
    return (v[:, 0].astype(float) + extra / gain).astype(v.dtype)[:, None]


def response(pair, x):
    u, v = pair
    return (x @ u[:, 0]) * v[:, 0].astype(float)


def layer(rule, a, b, c, rows):
    carry_b, carry_c, separate, subjects, minimum = RULES[rule]
    B, i, C, j, near, far = rows
    x, y = B[i], C[j]
    b_null = C[:-1] if separate else None
    c_null = B[:-1]
    if subjects:
        b_null = np.vstack((np.delete(B, i, axis=0), C))
        c_null = np.vstack((np.delete(C, j, axis=0), B))
    out = []
    for (u, _), subject, avoid in ((b, x, b_null), (c, y, c_null)):
        vec = key_for(u[:, 0], subject, avoid, near, far, minimum)
        check(np.isfinite(vec).all(), "nonfinite key")
        out.append(vec.astype(u.dtype)[:, None])
    new_b = (out[0], shifted(b, x, response(a, x)) if carry_b else b[1])
    residual = response(b, y) - response(new_b, y)
    new_c = (out[1], shifted(c, y, residual) if carry_c else c[1])
    return new_b, new_c


def rewrite(rule, a, b, c, rows):
    check(a.keys() == b.keys() == c.keys() == rows.keys() and b, "layer mismatch")
    pairs = {n: layer(rule, a[n], b[n], c[n], rows[n]) for n in b}
    return tuple({n: z[i] for n, z in pairs.items()} for i in (0, 1))
