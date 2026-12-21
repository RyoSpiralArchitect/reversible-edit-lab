"""Joint constrained routing of archived A+B and B+C responses in a single batch."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from knowledge_guard import normalize
from reuse_tools import check, old, plan, previous, read, subject_prompt
from reuse_write import response
from reversal_design import CAP, DEV, LANG, REF

# Clean or locally propagated rows, auxiliary subject constraints and calibration penalty.
CONTEXTS = {"plain": (False, False, 128.), "multi": (False, True, 8.),
            "focused": (False, True, 128.), "dynamic": (True, True, 128.)}
WIDE = {"single": (True, False, 128.), "varied": (True, True, 8.),
        "wide": (True, True, 128.), "static": (False, True, 128.)}
CONTEXTS.update(WIDE)
# Used as subjects of the additional direct-template background. All from #16.
BACKGROUND = ("Chad", "Grenada", "Suriname", "Jamaica", "Eritrea", "Togo",
              "Samoa", "Vanuatu", "Guinea", "Turkmenistan", "Tajikistan", "El Salvador")


def background():
    """Public control texts only. Use no control answers or observed tokens."""
    groups = [DEV, read(plan.PAST / "matched.json"), read(plan.PAST / "policy.json"),
              read(old.PREVIOUS / "sealed.json")["bank"], read(previous.OUT / "prompts.json")["bank"]]
    return list(dict.fromkeys(q for bank in groups for group in plan.PANELS for q in bank[group]))


def prompts(tok, requests, wide=False):
    check(set(requests) == {"B", "C"}, "unexpected request")
    bank = read(previous.CALIBRATION)
    edits, aux = [], []
    for role in "BC":
        r = requests[role]
        ids, i = subject_prompt(tok, r["prompt"], r["subject"])
        answer = tok.encode(r["target_new"]["str"], add_special_tokens=False)
        check(len(answer) == 1 and r["prompt"] in (CAP, LANG), "edit vocabulary")
        edits.append((ids + answer, i))
        relation = "capital" if r["prompt"] == CAP else "language"
        templates = DEV[relation]
        if wide:
            templates = [templates[0], bank[relation][1], bank[relation][2]]
        aux.extend(subject_prompt(tok, t, r["subject"]) for t in templates)
    calibration = bank["geo"] + bank["lang"] + bank["far"] + REF["calibration"]
    calibration += [t.format(s) for s in BACKGROUND for t in (CAP, LANG)]
    if wide:
        calibration = list(dict.fromkeys(calibration + background()))
    return edits + aux, [tok.encode(q, add_special_tokens=False) for q in calibration]


def routing(x, t, anchors, penalty):
    """Minimum W in the ridge metric with X W = T.

    Factor the equalities first to remove repeated causal prefixes. The
    remaining solve is over anchor rows, independent of the model width.
    """
    check(x.ndim == 2 and x.shape[0] == len(t) and t.ndim == 2 and t.shape[1] == 2
          and penalty > 0 and np.isfinite(x).all() and np.isfinite(t).all(), "bad system")
    p, s, q = np.linalg.svd(x, full_matrices=False)
    keep = s > s[0] * 1e-8
    q = q[keep]
    start = q.T @ ((p[:, keep].T @ t) / s[keep, None])
    check(np.max(np.abs(x @ start - t)) < 1e-7, "contradictory subject constraints")
    rows = normalize(anchors, x.shape[1])
    z = rows - (rows @ q.T) @ q
    w = start - z.T @ np.linalg.solve(z @ z.T + np.eye(len(z)) / penalty, rows @ start)
    check(np.max(np.abs(x @ w - t)) < 1e-7, "inaccurate solve")
    return w


def targets(a, b, c, x, y):
    """Only these two output vectors are carried to a new pair of keys."""
    return response(a, x) + response(b, x), response(b, y) + response(c, y)


def system(sequences, indices, aux):
    """An identity at the two subjects and zero on the other direct positions."""
    check(len(sequences) == len(indices) == 8, "context coverage")
    b, c = sequences[:2]
    x = np.vstack((b, c))
    t = np.zeros((len(x), 2))
    t[indices[0], 0] = 1.
    t[len(b) + indices[1], 1] = 1.
    if aux:
        x = np.vstack((x, *[r[i] for r, i in zip(sequences[2:], indices[2:], strict=True)]))
        t = np.vstack((t, np.repeat(np.eye(2), 3, axis=0)))
    return x, t


def context_batch(reader, torch, requests, a, b, c, rules):
    """Capture direct, development and background activations once.

    Dynamic streams simulate only the target-subject responses at earlier
    layers in temporary activations. All parameter tensors stay untouched.
    """
    check(a.keys() == b.keys() == c.keys() and b and rules, "layer mismatch")
    modes = {r in WIDE for r in rules}
    check(len(modes) == 1, "incompatible support sets")
    edits, anchors = prompts(reader.tok, requests, modes.pop())
    indices = [i for _, i in edits]
    streams = sorted({CONTEXTS[r][0] for r in rules})
    sequences = [ids for _ in streams for ids, _ in edits] + anchors
    width = max(map(len, sequences))
    batch = torch.tensor([s + [reader.tok.eos_token_id] * (width - len(s)) for s in sequences],
                         device="mps")
    results = {r: ({}, {}) for r in rules}
    inputs = {r: {} for r in rules}

    def hook(n):
        def collect(_, args, out):
            arr = args[0].detach().cpu().double().numpy()
            rows = [seq[:len(ids)] for seq, ids in zip(arr, sequences, strict=True)]
            # One representative per causal prefix in the expanded panel.
            if rules[0] in WIDE:
                unique = {tuple(seq[:j+1]): z for seq, part in zip(anchors, rows[-len(anchors):], strict=True)
                          for j, z in enumerate(part)}
                calibration = np.stack(list(unique.values()))
            else:
                calibration = np.vstack(rows[-len(anchors):])
            for i, dynamic in enumerate(streams):
                offset = i * len(edits)
                seq = rows[offset:offset + len(edits)]
                x, y = [s[j] for s, j in zip(seq[:2], indices[:2], strict=True)]
                values = targets(a[n], b[n], c[n], x, y)
                for rule in rules:
                    use_dynamic, aux, penalty = CONTEXTS[rule]
                    if use_dynamic != dynamic:
                        continue
                    check(n not in inputs[rule], "repeated layer")
                    inputs[rule][n] = system(seq, indices, aux)
                    w = routing(*inputs[rule][n], calibration, penalty)
                    for k, (value, dtype) in enumerate(zip(values, (b[n][0].dtype, c[n][0].dtype), strict=True)):
                        results[rule][k][n] = w[:, k:k+1].astype(dtype), value[:, None].astype(dtype)
                if dynamic:
                    out = out.clone()
                    for k, j in enumerate(indices):
                        role = k if k < 2 else (k - 2) // 3
                        out[offset + k, j] += torch.as_tensor(values[role], dtype=out.dtype, device=out.device)
            return out
        return collect

    handles = []
    try:
        for n in b:
            layer = reader.gpu.get_submodule(n.removesuffix(".weight"))
            handles.append(layer.register_forward_hook(hook(n)))
        reader.gpu.transformer(input_ids=batch, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    check(all(list(z) == list(b) for z in inputs.values()), "layer coverage")
    return results, inputs
