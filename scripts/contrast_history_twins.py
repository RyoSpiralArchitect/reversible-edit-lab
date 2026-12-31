"""Descriptive A/B factor contrasts. These do not enter any preregistered score."""
import argparse
import csv
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_history as h
import twin_plan as t
from audit_native_history import load
from reuse_tools import check, label, read, read_lines
from score_local_history import is_sha

PATH = t.OUT / "analysis/first_layer.csv"


def design():
    cases = t.allocate(read(t.SPEC))
    history = {tuple(r["arm"]): r["factors"] for r in read_lines(t.OUT / "history.jsonl")}
    check(read(t.REG)["protocol"]["cases"] == cases and len(history) == 32, "factor coverage")
    for group in range(1, 9):
        x, y = sorted(name for name, c in cases.items() if c["group"] == group)
        for ed in ("rome", "memit"):
            yield dict(group=group, editor=ed, layer=h.layers(ed)[0], case1=x, case2=y,
                       source1=history[x, ed], source2=history[y, ed])


def extract():
    """Only original local A and B files are needed. Do not read the evaluation questions."""
    for plan in design():
        values = {}
        row = dict(plan)
        for i in ("1", "2"):
            name = label((plan["case"+i], plan["editor"])) + ".npz"
            data = load(t.LOCAL / "history" / name, plan["source"+i])
            for term in ("Au", "Bu", "Av", "Bv"):
                v = data[term + plan["layer"]]
                check(v.dtype == h.original_dtype(plan["editor"]) and
                      v.shape == ((3072 if term[1] == "u" else 768), 1), "factor shape")
                row[term + i] = sha256(v.tobytes()).hexdigest()
                values[term + i] = v[:, 0].astype(float)
        a, b = [values[k+"v1"] - values[k+"v2"] for k in "AB"]
        # fsum with plain Python floats avoids platform-specific reduction order.
        dot = lambda x, y: math.fsum(float(i)*float(j) for i, j in zip(x, y, strict=True))
        aa, bb, ab, ss = dot(a, a), dot(b, b), dot(a, b), dot(a+b, a+b)
        check(min(aa, bb) > 0, "zero contrast")
        row.update(aa=aa, bb=bb, ab=ab, ss=ss, cosine=ab/math.sqrt(aa*bb), ratio=math.sqrt(ss/bb))
        yield row


def verify(rows):
    for plan, row in zip(design(), rows, strict=True):
        check(all(str(row[k]) == str(v) for k, v in plan.items()), "wrong A/B sources")
        check(all(is_sha(row[k+i]) for k in ("Au", "Bu", "Av", "Bv") for i in "12"), "column digest")
        check(len({row[k+i] for k in ("Au", "Bu") for i in "12"}) == 1, "input columns differ")
        check(all(row[k+"1"] != row[k+"2"] for k in ("Av", "Bv")), "equal output column")
        aa, bb, ab, ss, c, r = [float(row[k]) for k in ("aa", "bb", "ab", "ss", "cosine", "ratio")]
        check(all(math.isfinite(x) for x in (aa, bb, ab, ss, c, r))
              and min(aa, bb) > 0 and ss >= 0 and abs(c) <= 1 + 1e-10
              and math.isclose(aa + bb + 2*ab, ss, rel_tol=1e-12, abs_tol=1e-10)
              and math.isclose(ab/math.sqrt(aa*bb), c, rel_tol=1e-12, abs_tol=1e-10)
              and math.isclose(math.sqrt(ss/bb), r, rel_tol=1e-12), "inconsistent contrast")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", type=Path, help="write from original local factors to a new file")
    opt = parser.parse_args()
    if opt.extract:
        rows = list(extract())
        verify(rows)
        with opt.extract.open("x", newline="") as out:
            w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    else:
        with PATH.open() as f:
            rows = list(csv.DictReader(f))
        verify(rows)
    for ed in ("rome", "memit"):
        sub = [r for r in rows if r["editor"] == ed]
        for metric in ("cosine", "ratio"):
            vals = [float(r[metric]) for r in sub]
            print(ed, metric, len(vals), min(vals), max(vals))


if __name__ == "__main__":
    main()
