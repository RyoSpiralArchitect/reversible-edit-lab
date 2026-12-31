"""Quantify prior FP32 memo differences from original local factors without a model pass."""
import argparse
import csv
from pathlib import Path
import math
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_history as h
import twin_plan as t
from audit_history_twins import apply, state
from audit_native_history import load
from reuse_tools import check, digest, label, read, read_lines
from reversal_design import REF

PATH = t.OUT / "analysis/previous_rounding.csv"


def receipts():
    full, fp = [read_lines(h.OUT / (step + ".jsonl")) for step in ("write", "compact")]
    order = read(h.REG)["protocol"]["order"]
    check(len(order) == 48, "arm count")
    for arm, actual, memo in zip(order, full, fp, strict=True):
        check(arm == actual["arm"] == memo["arm"], "arm order")
        yield arm, actual, memo


def extract(model):
    from safetensors import safe_open
    path = model / "model.safetensors"
    check(digest(path) == REF["model_files"][path.name], "model pin")
    with safe_open(path, framework="numpy") as f:
        base = {n: f.get_tensor(n.removeprefix("transformer.")) for n in h.layers("memit")}
    for arm, actual, memo in receipts():
        layers = h.layers(arm[1])
        starts = []
        for stage, record, tag in (("write", actual, "replay"), ("compact", memo, "memo")):
            arrays = load(h.LOCAL / stage / (label(arm) + ".npz"), record["factors"])
            starts.append((arrays, tag, base))
        for phase, role in (("pre", "B"), ("state", "C")):
            starts = [(arrays, tag, apply(before, arrays, tag + "/" + role + "/", layers))
                      for arrays, tag, before in starts]
            left, right = [row[2] for row in starts]
            yield dict(case=arm[0], editor=arm[1], phase=phase, replay=state(left), memo=state(right),
                       n=sum(base[name].size for name in layers),
                       unequal=sum(int(np.count_nonzero(left[name] != right[name])) for name in layers),
                       max_abs=max(float(np.abs(left[name] - right[name]).max()) for name in layers))


def verify(rows):
    expected = ((arm, ph, a["variants"]["replay"][ph], b["variants"]["memo"][ph])
                for arm, a, b in receipts() for ph in ("pre", "state"))
    for row, (arm, phase, actual, memo) in zip(rows, expected, strict=True):
        check([row["case"], row["editor"]] == arm and row["phase"] == phase and
              row["replay"] == actual and row["memo"] == memo, "saved state mismatch")
        n, unequal, error = int(row["n"]), int(row["unequal"]), float(row["max_abs"])
        check(n == 3072*768*len(h.layers(arm[1])) and 0 <= unequal <= n and math.isfinite(error) and
              error >= 0 and ((unequal == 0) == (error == 0)) and (actual != memo or unequal == 0),
              "inconsistent numeric difference")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    check(bool(opt.out) == bool(opt.model), "use both --out and --model to extract")
    if opt.out:
        rows = list(extract(opt.model))
        verify(rows)
        with opt.out.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with PATH.open() as f:
            rows = list(csv.DictReader(f))
        verify(rows)
    for ed in ("rome", "memit"):
        for phase in ("pre", "state"):
            group = [r for r in rows if r["editor"] == ed and r["phase"] == phase]
            print(ed, phase, sum(int(r["unequal"]) for r in group), "/", sum(int(r["n"]) for r in group),
                  "max abs", max(float(r["max_abs"]) for r in group))


if __name__ == "__main__":
    main()
