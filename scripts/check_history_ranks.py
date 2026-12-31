"""Descriptive rank check on the new pairs and previously exposed panels.

Added after seeing the twin readout. Neither the negative-B comparison nor
the old panel is an independent replication or a candidate selector.
The same-subject alternative B projection is a further exploratory control.
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_history as h
import one_pass_plan as p
import run_native_history as old
import twin_plan as t
from audit_native_history import load
from readout_history_twins import CHANNELS, OUT, VOCAB, design
from reuse_tools import check, digest, label, read, read_lines
from reversal_design import REF

RANKS = (*CHANNELS, "negative_b")
CATEGORIES = ("twins", "conflicting_targets", "different_subjects", "different_relations")


def plan():
    for item in design():
        yield {k: item[k] for k in ("case", "editor", "layer", "city", "bc", "memo")} | {"group": "twins"}
    cases = read(p.MANIFEST)["cases"]
    for arm, split, compiled in zip(p.arms(cases), read_lines(old.OUT / "split.jsonl"),
                                    read_lines(old.OUT / "prepare.jsonl"), strict=True):
        check(list(arm) == split["arm"] == compiled["arm"], "order")
        name, editor = arm
        case = cases[name]
        yield dict(case=name, editor=editor, layer=h.layers(editor)[0],
                   city=case["A"]["target_new"]["str"].strip(), bc=split["BC"]["arrays"],
                   memo=compiled["vectors"], group=case["pair"])


def extract(model, twin_rows):
    """Use the explicit leading-space vocabulary and a Gram-Schmidt calculation."""
    from safetensors import safe_open
    for name in ("model.safetensors", "vocab.json"):
        check(digest(model / name) == REF["model_files"][name], "pin")
    vocab = read(model / "vocab.json")
    with safe_open(model / "model.safetensors", framework="numpy") as f:
        matrix = f.get_tensor("wte.weight").astype(np.float64)
    check(matrix.shape == (VOCAB, 768), "embedding shape")
    alternatives = t.twins(t.allocate(read(t.SPEC)))
    for record in plan():
        arm = (record["case"], record["editor"])
        twin = record["group"] == "twins"
        bc_dir, r_dir = ((t.LOCAL / "addition", t.LOCAL / "compile") if twin else
                         (old.LOCAL / "BC", old.LOCAL / "vectors"))
        filename, layer = label(arm)+".npz", record["layer"]
        b = load(bc_dir / filename, record["bc"])["Bv" + layer][:, 0].astype(np.float64)
        r = load(r_dir / filename, record["memo"])[layer].astype(np.float64)
        q = b / math.sqrt(math.fsum(float(x)**2 for x in b))
        w = r - math.fsum(float(x*y) for x, y in zip(q, r, strict=True))*q
        idx = vocab["Ġ" + record["city"]]
        check(np.linalg.norm(w) > 0, "zero residual")
        record["city_id"] = idx
        scores = matrix @ np.column_stack((b, r, w, -b))
        check(np.isfinite(scores).all(), "non-finite scores")
        for i, key in enumerate(RANKS):
            record[key] = 1 + int((scores[:, i] > scores[idx, i]).sum())
            if twin and key in CHANNELS:
                row = twin_rows[arm]
                other = vocab["Ġ" + row["other"]]
                check(idx == int(row["city_id"]) and other == int(row["other_id"])
                      and np.allclose(scores[[idx, other], i],
                                      [float(row[key + "_" + z]) for z in ("own", "other")],
                                      rtol=1e-10, atol=1e-9), "candidate score drift")
        record.update(other_bc="", other_b_rank="", other_b_margin="")
        if twin:
            sibling = (alternatives[arm[0]], arm[1])
            record["other_bc"] = twin_rows[sibling]["bc"]
            alt = load(bc_dir / (label(sibling)+".npz"), record["other_bc"])
            q2 = alt["Bv" + layer][:, 0].astype(np.float64)
            q2 /= np.linalg.norm(q2)
            crossed = matrix @ (r - q2 * (q2 @ r))
            record["other_b_rank"] = 1 + int((crossed > crossed[idx]).sum())
            record["other_b_margin"] = float(crossed[idx] - crossed[vocab["Ġ"+twin_rows[arm]["other"]]])
        yield record


def check_rows(rows, twin_rows):
    alternatives = t.twins(t.allocate(read(t.SPEC)))
    words = {}
    for expected, r in zip(plan(), rows, strict=True):
        check(all(r[k] == v for k, v in expected.items()), "rank pairing")
        check(0 <= int(r["city_id"]) < VOCAB and all(1 <= int(r[k]) <= VOCAB for k in RANKS), "rank range")
        token = int(r["city_id"])
        check(words.setdefault(r["city"], token) == token, "inconsistent city ID across editors")
        check(int(r["stored_b"])+int(r["negative_b"]) <= VOCAB + 1, "opposite ranks")
        if r["group"] == "twins":
            raw = twin_rows[r["case"], r["editor"]]
            check(int(raw["city_id"]) == int(r["city_id"]) and
                  all(int(raw[k+"_rank"]) == int(r[k]) for k in CHANNELS), "rank drift")
            sibling = twin_rows[alternatives[r["case"]], r["editor"]]
            check(sibling["bc"] == r["other_bc"] and 1 <= int(r["other_b_rank"]) <= VOCAB
                  and math.isfinite(float(r["other_b_margin"])) and
                  (float(r["other_b_margin"]) >= 0 or int(r["other_b_rank"]) > 1), "wrong B swap")
        else:
            check(all(r[k] == "" for k in ("other_bc", "other_b_rank", "other_b_margin")),
                  "no alternative B in prior records")
    check(len(rows) == 80, "missing rank")
    check(len(words) == len(set(words.values())) == 40, "distinct city IDs")
    result = []
    for group in CATEGORIES:
        for ed in ("rome", "memit"):
            block = [r for r in rows if r["group"] == group and r["editor"] == ed]
            check(len(block) == (16 if group == "twins" else 8), "missing group")
            result.append(dict(group=group, editor=ed,
                               **{k: median(int(r[k]) for r in block) for k in RANKS}))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--folder", type=Path, default=OUT)
    opt = parser.parse_args()
    with (opt.folder / "readout.csv").open() as f:
        twins = {(r["case"], r["editor"]): r for r in csv.DictReader(f)}
    path = opt.folder / "ranks.csv"
    if opt.model is not None:
        rows = list(extract(opt.model, twins))
        summary = check_rows(rows, twins)
        with path.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with path.open() as f:
            summary = check_rows(list(csv.DictReader(f)), twins)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
