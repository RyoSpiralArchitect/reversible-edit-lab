"""Post-comparison precision control. Requires A to synthesize the unrounded response."""
import argparse
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_first_reconstruction as score
from audit_native_history import same
from reuse_tools import check, digest, read, read_lines
from reversal_design import save

PATH = score.f.OUT / "response_precision.json"
WIDTHS = ("float32", "float64")


def variant(x, a, b, stored, vhat, base, mode):
    """Hold factor types and installation constant. Change just the storage of the sum."""
    import torch
    u, v = a
    key, value = b
    g = x @ key
    direct = g * value.astype(float)
    total = (x @ u) * v.astype(float) + direct
    check(same(total.astype(stored.dtype), stored), "sum disagrees with archive")
    r = total.astype(mode)
    estimated = ((r.astype(float) - direct) / g).astype(value.dtype)
    if r.dtype == stored.dtype:
        check(same(estimated, vhat), "native precision disagrees")
    # Use the original CPU Torch operation as a check on the NumPy comparison.
    def layer(left, right):
        delta = torch.from_numpy(left[:, None]) @ torch.from_numpy(right[None, :])
        return torch.from_numpy(base).clone().add_(delta.float()).numpy()

    original = layer(u, v)
    result = layer(key, estimated)
    check(np.isfinite(result).all() and np.isfinite(original).all(), "non-finite layer")
    return dict(column=sha256(estimated.tobytes()).hexdigest(), same_v=same(v, estimated),
                same_state=same(original, result), unequal=int(np.count_nonzero(original != result)),
                max_abs=float(np.abs(original.astype(float)-result).max()))


def measure(model):
    import torch
    torch.set_num_threads(1)
    for header, inputs in score.examples(model, score.receipts()):
        yield dict(arm=header["arm"], estimate=header["estimate"],
                   **{k: variant(*inputs, k) for k in WIDTHS})


def verify(rows, reference):
    check(len(rows) == len(reference) == 80, "precision coverage")
    for row, ref, lock in zip(rows, reference, read_lines(score.f.PREDICTIONS), strict=True):
        check(row["arm"] == ref["arm"] == lock["arm"]
              and row["estimate"] == ref["estimate"] == lock["estimate"], "precision pairing")
        native = "float32" if row["arm"][1] == "rome" else "float64"
        # A fixed B key, base and addition must give the same comparison
        # whenever the two storage modes produce the same estimated column.
        if row["float32"]["column"] == row["float64"]["column"]:
            check(row["float32"] == row["float64"], "identical estimate, inconsistent installation")
        for k in WIDTHS:
            result = row[k]
            n, mx = result["unequal"], result["max_abs"]
            check(score.is_sha(result["column"]) and result["same_v"] == int(result["column"] == ref["av"])
                  and type(n) == int and 0 <= n <= score.ELTS and math.isfinite(mx) and mx >= 0
                  and (n == 0) == (mx == 0.) and result["same_state"] in (0, 1)
                  and (not result["same_state"] or n == 0)
                  and (not (ref["same_u"] and result["same_v"]) or result["same_state"]), "precision counts")
            if k == native:
                check(result["column"] == lock["v"] and all(result[key] == ref[key]
                      for key in ("same_v", "same_state", "unequal", "max_abs")),
                      "Torch and NumPy disagree")
    summary = []
    for group in ("same", "other"):
        for editor in score.ED:
            block = [row for row, ref in zip(rows, reference, strict=True) if row["arm"][1] == editor
                     and (ref["group"] in score.GROUPS[:2]) == (group == "same")]
            check(len(block) == (24 if group == "same" else 16), "precision groups")
            for k in WIDTHS:
                summary.append(dict(group=group, editor=editor, precision=k, n=len(block),
                                    **{field: sum(row[k][field] for row in block)
                                       for field in ("same_v", "same_state", "unequal")}))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="recompute with private inputs and Torch")
    parser.add_argument("--out", type=Path, help="write new results instead of checking the stored file")
    args = parser.parse_args()
    original = read(score.RESULT)
    score.audit(original)
    if args.out:
        check(args.model is not None, "model required")
        records = list(measure(args.model))
        save(args.out, dict(source=digest(score.RESULT), rows=records, summary=verify(records, original["rows"])))
    else:
        stored = read(PATH)
        check(stored["source"] == digest(score.RESULT)
              and verify(stored["rows"], original["rows"]) == stored["summary"], "precision summary")
        if args.model is not None:
            check(list(measure(args.model)) == stored["rows"], "local precision drift")
        for row in stored["summary"]:
            print(row)
