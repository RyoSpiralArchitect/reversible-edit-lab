"""Reproduce the two directional comparisons and the separate held-out policy audit."""
import argparse
from collections import Counter
import csv
from fractions import Fraction
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_edit_c_pareto import compare
from audit_reversal import audit
from edit_c_observations import AXES
from reversal_design import (EDITORS, LIMITS, PATHS, SELECTORS, cases, check, label, save,
                             scheduled, violations)

OUTCOMES = {"near": 12, "B_para": 3, "far_changed": 12, "C_para": 3}
PRIMARY = ("near", "B_para")


def metric(p, axis):
    if axis == "near":
        return p.scores["geo_changed"] + p.scores["lang_changed"]
    return p.scores[axis]


def difference(pairs, axis):
    if not pairs:
        return None
    return sum(metric(a, axis) - metric(b, axis) for a, b in pairs)


def weighted(groups, axis):
    """Keep groups with zero difference. A group without a pair has no effect estimate."""
    available = [group for group in groups if group]
    if not available:
        return None
    total = sum(Fraction(difference(group, axis), len(group)) for group in available)
    return float(total / (len(available) * OUTCOMES[axis]))


def paired(rows, names=PATHS):
    result = compare(rows, *names)
    result["selection"] = {f"{i}{j}": sum((a is not None, b is not None) == (i, j) for a, b in rows)
                           for i, j in product(range(2), repeat=2)}
    pairs = [(a, b) for a, b in rows if a is not None and b is not None]
    check(len(pairs) == result["n"], "missing axes on a measured pair")
    result["old_a"] = {name: [sum(getattr(p, name) for p in side) for side in zip(*pairs)]
                       for name in ("a_before", "a_after")}
    delta = [metric(a, "near") - metric(b, "near") for a, b in pairs]
    result["axes"]["near"] = {
        "values": [sum(metric(p, "near") for p in side) for side in zip(*pairs)] if pairs else [None, None],
        "wins": [sum(d < 0 for d in delta), delta.count(0), sum(d > 0 for d in delta)]}
    return result


def support(frozen, keys, common):
    coords = {(k, e): set(scheduled(frozen[label((k, e, PATHS[0]))], "matched"))
              for k, e in product(keys, EDITORS)}
    if common:
        for k in keys:
            shared = set.intersection(*(coords[k, e] for e in EDITORS))
            for e in EDITORS:
                coords[k, e] = shared
    return coords


def directional(frozen, panel, measurements, common=False):
    coords = support(frozen, panel, common)
    result = {}
    for e in EDITORS:
        groups = {k: [tuple(measurements[k, e, p][d] for p in PATHS) for d in sorted(coords[k, e])]
                  for k in panel}
        pooled = [pair for group in groups.values() for pair in group]
        stats = paired(pooled)
        stats["supported"] = sum(bool(group) for group in groups.values())
        stats["both_direct"] = sum(x.joint and y.joint for x, y in pooled)
        stats["by_triple"] = {k: {"n": len(g), **{a: difference(g, a) for a in OUTCOMES}}
                             for k, g in groups.items()}
        stats["pooled_delta"] = {a: difference(pooled, a) for a in OUTCOMES}
        stats["equal_triple_rate_delta"] = {a: weighted(groups.values(), a) for a in OUTCOMES}
        result[e] = stats
    for weight in ("pooled_delta", "equal_triple_rate_delta"):
        result[weight] = verdict(result["rome"][weight], result["memit"][weight])
    return result


def verdict(rome, memit):
    def axis(k):
        x, y = rome[k], memit[k]
        if x is None or y is None:
            return "undefined"
        if x == 0 or y == 0:
            return "tie"
        if x < 0 < y:
            return "replicated"
        if y < 0 < x:
            return "opposite"
        return "same_sign"
    axes = {k: axis(k) for k in PRIMARY}
    joint = None if "undefined" in axes.values() else all(v == "replicated" for v in axes.values())
    return {**axes, "both": joint}


def selected(frozen, measurements, key, editor, path, selector):
    arm = key, editor, path
    pick = frozen[label(arm)]["choices"][selector]
    if not pick:
        return None
    return measurements[arm][tuple(pick["dose"])]


def tally(decisions):
    measured = [p for p in decisions if p is not None]
    failures = [violations(p, LIMITS) for p in measured]
    return {"scheduled": len(decisions), "decisions_measured": len(decisions), "technical_missing": 0,
            "selected": len(measured), "abstained": len(decisions) - len(measured),
            "B_direct": sum(p.scores["B_direct"] for p in measured),
            "C_direct": sum(p.scores["C_direct"] for p in measured),
            "both_direct": sum(p.joint for p in measured), "pass": failures.count([]),
            "failures": dict(Counter(f for row in failures for f in row))}


def policy(frozen, panel, measurements, editor):
    decisions = {(p, s): [selected(frozen, measurements, k, editor, p, s) for k in panel]
                 for p, s in product(PATHS, SELECTORS)}
    return {"counts": {p: {s: tally(decisions[p, s]) for s in SELECTORS} for p in PATHS},
            "paths": {s: paired(list(zip(*(decisions[p, s] for p in PATHS), strict=True))) for s in SELECTORS},
            "selectors": {p: paired(list(zip(*(decisions[p, s] for s in SELECTORS), strict=True)), SELECTORS)
                          for p in PATHS}}


def summarize(frozen, data):
    result = {}
    for panel in ("wording", "new"):
        keys = [k for k, c in cases().items() if c["panel"] == panel]
        result[panel] = {"triples": len(keys)}
        for name in ("development", "matched"):
            result[panel][name] = {
                kind: directional(frozen, keys, data[name], common=(kind == "common"))
                for kind in ("all", "common")}
        result[panel]["policy"] = {e: policy(frozen, keys, data["policy"], e) for e in EDITORS}
        result[panel]["search"] = {e: {p: tally([selected(frozen, data["development"], k, e, p, "baseline")
                                                for k in keys]) for p in PATHS} for e in EDITORS}
    return result


def points_csv(stream, frozen, data):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["panel", "case", "AB", "C", "editor", "path", "bank", "selector", "g", "h",
                     "status", "joint", "A_before", "A_after", *AXES, "violations"])
    for k, c in cases().items():
        for e, p in product(EDITORS, PATHS):
            arm = k, e, p
            entry = frozen[label(arm)]
            fixed = [c["panel"], k, c["pair"], c["relation"], e, p]
            for name in data:
                if name == "policy":
                    schedule = [(s, tuple(t["dose"]) if t else None) for s, t in entry["choices"].items()]
                else:
                    schedule = [("", d) for d in scheduled(entry, "matched")]
                for s, dose in schedule:
                    if dose is None:
                        writer.writerow([*fixed, name, s, "", "", "abstain", *([""] * (len(AXES) + 4))])
                        continue
                    x = data[name][arm][dose]
                    writer.writerow([*fixed, name, s, *dose, "measured", int(x.joint), int(x.a_before), int(x.a_after),
                                     *[x.scores[a] for a in AXES], " ".join(violations(x, LIMITS))])


def contrasts_csv(stream, summary):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["panel", "case", "bank", "support", "editor", "pairs", *OUTCOMES])
    for panel, row in summary.items():
        for bank, kind, e in product(("development", "matched"), ("all", "common"), EDITORS):
            for key, r in row[bank][kind][e]["by_triple"].items():
                writer.writerow([panel, key, bank, kind, e, r["n"], *[r[k] for k in OUTCOMES]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    frozen, data = audit()
    result = summarize(frozen, data)
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "summary.json", result)
    with (args.out / "points.csv").open("x", newline="") as stream:
        points_csv(stream, frozen, data)
    with (args.out / "contrasts.csv").open("x", newline="") as stream:
        contrasts_csv(stream, result)
    for panel, row in result.items():
        for name, kind in product(("development", "matched"), ("all", "common")):
            for e in EDITORS:
                r = row[name][kind][e]
                print(panel, name, kind, e, r["n"], r["supported"], r["both_direct"],
                      *[r["axes"][a]["values"] for a in OUTCOMES])
        for e, p, s in product(EDITORS, PATHS, SELECTORS):
            r = row["policy"][e]["counts"][p][s]
            print(panel, e, p, s, *(r[a] for a in ("scheduled", "selected", "both_direct", "pass")))


if __name__ == "__main__":
    main()
