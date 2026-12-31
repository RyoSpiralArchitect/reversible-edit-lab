"""Re-score the #18 boundary crossings and B-only swaps without a model."""
import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_bc
from diagnose_reuse import B_KEYS, HISTORY, KEYS, METHODS, OUT, RAW
from edit_c_observations import succeeds
from reuse_tools import bc, check, digest, plan, read, read_lines
from reversal_design import save


def margins(rows):
    pairs = [(r, k) for r in rows for k in B_KEYS[1:]]
    d = [(r["pre"]["0"]["first"][k]["margin"], r["pre"]["1"]["first"][k]["margin"])
         for r, k in pairs]
    losses = Counter("".join(str(int(r["pre"][b]["prefix"][k])) for b in "01") for r, k in pairs
                     if r["points"]["00"]["prefix"][k] and not r["points"]["11"]["prefix"][k])
    return dict(n=len(d), raw=median(a for a, _ in d), protected=median(b for _, b in d),
                change=median(b - a for a, b in d), lower=sum(a > b for a, b in d),
                crossed_down=sum(a > 0 >= b for a, b in d), crossed_up=sum(a <= 0 < b for a, b in d),
                loss_pre_by_bit=dict(losses))


def scores(row, bit, method, targets, decoded):
    p = row["points"][bit][method]
    check(set(p["margin"]) == set(B_KEYS) and all(math.isfinite(x) for x in p["margin"].values())
          and set(p["text"]) == set(p["ids"]) == set(KEYS), "bad B probes")
    for k, ids in p["ids"].items():
        check(1 <= len(ids) <= 6 and all(type(i) is int and 0 <= i <= 50256 for i in ids)
              and 50256 not in ids[:-1] and (len(ids) == 6 or ids[-1] == 50256)
              and decoded.setdefault(tuple(ids), p["text"][k]) == p["text"][k], "invalid generation")
    hits = {k: int(succeeds({"text": p["text"][k]}, targets[k])) for k in KEYS}
    return dict(hits=hits, margin=p["margin"])


def counts(rows, bit, method):
    z = [r[bit][method] for r in rows]
    pairs = [(r[bit]["ss"]["hits"][k], r[bit][method]["hits"][k]) for r in rows for k in B_KEYS[1:]]
    return dict(n=len(z), direct=sum(r["hits"]["B"] for r in z), para=sum(b for _, b in pairs),
                margin=median(r["margin"][k] for r in z for k in B_KEYS[1:]),
                gained=sum(a < b for a, b in pairs), lost=sum(a > b for a, b in pairs),
                old_A=sum(r["hits"]["A"] for r in z))


def analyze():
    cases, bank, _, (_, _, locks, archived) = analyze_bc.receipts()
    for step, file in (("history", HISTORY), ("diagnose", RAW)):
        check(read(OUT / (step + ".finished.json"))["sha256"] == digest(file), "receipt drift")
    rows = read_lines(RAW)
    arms = [a for a in plan.arms(cases) if a[2] == "stale"]
    check([tuple(r["arm"]) for r in rows] == [a[:2] for a in arms]
          and [tuple(r["arm"]) for r in read_lines(HISTORY)] == arms, "coverage")
    old = {tuple(r["arm"]): r for r in archived}
    lock = {tuple(r["arm"]): r for r in locks}
    decoded, scored = {}, {}
    drift = Counter()
    margin_error = []
    for r in rows:
        arm = tuple(r["arm"])
        targets = bc.compiled(cases[arm[0]], bank)[1]
        check(list(r["points"]) == ["0", "1"] and
              all(tuple(p) == METHODS for p in r["points"].values()), "method schedule")
        scored[arm] = {bit: {m: scores(r, bit, m, targets, decoded) for m in METHODS} for bit in "01"}
        for path, method in zip(plan.PATHS, ("ss", "ff"), strict=True):
            for bit in "01":
                ref = old[(*arm, path)]["pre"][bit]
                point = r["points"][bit][method]
                check(ref["state"] == point["state"] == lock[(*arm, path)]["pre"][bit], "state drift")
                for k in KEYS:
                    drift["sequences"] += int(point["ids"][k] != ref["ids"][k])
                    drift["labels"] += int(scored[arm][bit][method]["hits"][k] != ref["prefix"][k])
                margin_error.extend(abs(ref["first"][k]["margin"] - point["margin"][k]) for k in B_KEYS)

    result = dict(endpoint_mismatches=dict(drift), max_absolute_margin_difference=max(margin_error))
    for editor in ("all", *plan.EDITORS):
        subset = [v for (k, e), v in scored.items() if e == editor or editor == "all"]
        baseline = {path: margins([r for (_, e, p), r in old.items()
                                  if p == path and (editor == "all" or editor == e)]) for path in plan.PATHS}
        effects = {b: {m: counts(subset, b, m) for m in METHODS} for b in "01"}
        result[editor] = dict(archived=baseline, effects=effects)
    result["by_pair"] = {
        pair: {b: {m: counts([v for (k, e), v in scored.items() if cases[k]["pair"] == pair], b, m)
                   for m in METHODS} for b in "01"} for pair in sorted({c["pair"] for c in cases.values()})}
    result["layers"] = {}
    for editor in plan.EDITORS:
        subset = [r for r in rows if r["arm"][1] == editor]
        for layer in subset[0]["comparison"]["0"]:
            geom = [r["comparison"]["0"][layer] for r in subset]
            s = {k: sum(z[k] for z in geom) if k.startswith("same_") else median(z[k] for z in geom)
                 for k in geom[0]}
            for code in "sf":
                t = [r["response"][code][layer] for r in subset]
                ratios = [a for z in t for a in z["response_ratio"][1:]]
                s[code] = dict(max_direct_error=max(z["relative_error"][0] for z in t),
                               median_para_ratio=median(ratios), reduced=sum(x < 1 for x in ratios))
            result["layers"][editor + "." + layer] = s
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    save(parser.parse_args().out, analyze())
