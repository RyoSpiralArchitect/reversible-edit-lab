"""Model-free Pareto analysis of the saved gains and optional full MPS sweep."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_c_observations import (ARCHIVE, AXES, MAXIMIZE, PANELS, PATHS, POLICY, ROOT,
                                 check, cost, digest, historical_cost, load_archive, load_device)


def vector(point):
    return tuple(point.scores[k] if k in MAXIMIZE else -point.scores[k] for k in AXES)


def dominates(x, y):
    return x != y and all(a >= b for a, b in zip(x, y, strict=True))


def frontier(points):
    """Keys of complete nondominated observations. Equal vectors both survive."""
    vectors = {key: vector(p) for key, p in points.items() if p.complete}
    return {k for k, v in vectors.items() if not any(dominates(u, v) for u in vectors.values())}


def validate_limits(limits):
    counts = {"min_B_para": 3, "min_C_para": 3, "max_near_changed": 12, "max_far_changed": 12}
    kl = {f"max_{g}_kl" for g in PANELS}
    check(set(limits) == {"name", *counts, *kl}, "missing or unknown policy field")
    for key, n in counts.items():
        check(type(limits[key]) is int and 0 <= limits[key] <= n, f"invalid count for {key}")
    for key in kl:
        value = limits[key]
        check(type(value) in (int, float) and math.isfinite(value) and value >= 0, f"invalid {key}")


def violations(p, limits):
    """Return all binding failures. Incomplete observations have no verdict."""
    if not p.complete:
        return None
    s = p.scores
    tests = {
        "joint": p.joint,
        "A_absent": p.a_after is False,
        "B_para": s["B_para"] >= limits["min_B_para"],
        "C_para": s["C_para"] >= limits["min_C_para"],
        "near": s["geo_changed"] + s["lang_changed"] <= limits["max_near_changed"],
        "far": s["far_changed"] <= limits["max_far_changed"],
        **{g + "_kl": s[g + "_kl"] <= limits[f"max_{g}_kl"] for g in PANELS},
    }
    return [name for name, ok in tests.items() if not ok]


def eligible(p, limits):
    return violations(p, limits) == []


def select(points, limits):
    joint = [gh for gh, p in points.items() if p.joint]
    feasible = {gh: p for gh, p in points.items() if eligible(p, limits)}
    unresolved = sum(not points[gh].complete for gh in joint)
    observed = min(frontier(feasible), key=cost, default=None)
    baseline = min(joint, key=cost, default=None)
    better = None
    if baseline is not None and points[baseline].complete:
        target = vector(points[baseline])
        better = sorted((gh for gh, p in points.items() if p.complete and dominates(vector(p), target)),
                        key=historical_cost)
    return {
        "baseline": baseline,
        "baseline_eligible": baseline in feasible if better is not None else None,
        "observed_dominators_of_baseline": better,
        "joint": len(joint),
        "unscored_joint": unresolved,
        "observed_feasible": len(feasible),
        "observed_pick": observed,
        "constrained": None if unresolved else observed,
        "status": "unresolved" if unresolved else "selected" if observed else "abstain",
    }


def compare(pairs, left="stale", right="fresh"):
    """Matched complete vectors only. Count one-sided changes by prompt identity."""
    pairs = [(a, b) for a, b in pairs if a and b and a.complete and b.complete]
    axes = {}
    for k in AXES:
        values = [(a.scores[k], b.scores[k]) for a, b in pairs]
        sign = 1 if k in MAXIMIZE else -1
        d = [sign * (x - y) for x, y in values]
        reducer = median if k.endswith("_kl") else sum
        axes[k] = {"wins": [sum(x > 0 for x in d), d.count(0), sum(x < 0 for x in d)],
                   "values": [reducer(v) for v in zip(*values)] if values else [None, None]}
    masks = {}
    for group in PANELS:
        counts = Counter((int(x), int(y)) for a, b in pairs
                         for x, y in zip(a.changes[group], b.changes[group], strict=True))
        masks[group] = {str(i) + str(j): counts[i, j] for i in (0, 1) for j in (0, 1)}
    return {"order": [left, right], "n": len(pairs), "axes": axes, "change_masks": masks}


def analyze(cells, limits):
    """Cells are already partitioned by data source and search grid."""
    rows, cases, matched = [], [], []
    by_selector = {"baseline": [], "constrained": []}
    within = {p: [] for p in PATHS}
    for key, arms in sorted(cells.items()):
        grid, algorithm, pair, c = key
        left, right = (arms[p] for p in PATHS)
        check(left.keys() == right.keys(), "mismatched gains")
        matched.extend((left[gh], right[gh]) for gh in sorted(left))
        pooled = frontier({(p, gh): v for p in PATHS for gh, v in arms[p].items()})
        tag = {"grid": grid, "algorithm": algorithm, "pair": pair, "C": c}
        case = dict(tag)
        for path in PATHS:
            points = arms[path]
            selected = select(points, limits)
            front = frontier(points)
            case[path] = {**selected, "front": len(front), "pooled_front": sum(p == path for p, _ in pooled)}
            within[path].append((points.get(selected["baseline"]), points.get(selected["constrained"])))
            for gh, p in sorted(points.items()):
                rows.append({
                    **tag, "path": path, "C_gain": gh[0], "B_boost": gh[1],
                    "screen_B": int(p.screen[0]) if p.screen else None,
                    "screen_C": int(p.screen[1]) if p.screen else None,
                    "joint": int(p.joint), "A_before": int(p.a_before),
                    "A_after": None if p.a_after is None else int(p.a_after),
                    **{k: p.scores[k] for k in AXES},
                    "complete": int(p.complete),
                    "front": int(gh in front) if p.complete else None,
                    "pooled_front": int((path, gh) in pooled) if p.complete else None,
                    "baseline": int(gh == selected["baseline"]),
                    "eligible": int(eligible(p, limits)) if p.complete else None,
                    "violations": "|".join(violations(p, limits)) if p.complete else None,
                    "constrained": None if selected["status"] == "unresolved" else int(gh == selected["constrained"]),
                })
        for mode in by_selector:
            by_selector[mode].append(tuple(arms[p].get(case[p][mode]) for p in PATHS))
        cases.append(case)
    coverage = {}
    for path in PATHS:
        arm = [r for r in rows if r["path"] == path]
        coverage[path] = {
            "points": len(arm),
            "missing": {k: sum(r[k] is None for r in arm) for k in AXES},
            **{k: sum(r[k] for r in arm if r[k] is not None)
               for k in ("complete", "front", "pooled_front", "joint", "baseline", "eligible")},
            "dominated_baselines": sum(bool(case[path]["observed_dominators_of_baseline"]) for case in cases),
            "baseline_eligible": sum(case[path]["baseline_eligible"] is True for case in cases),
            "failures_among_scored_joint": dict(sorted(Counter(
                reason for r in arm if r["joint"] and r["violations"] for reason in r["violations"].split("|")
            ).items())),
            "unscored_joint": sum(case[path]["unscored_joint"] for case in cases),
            **{k: sum(case[path]["status"] == k for case in cases)
               for k in ("selected", "abstain", "unresolved")},
        }
    summary = {
        "coverage": coverage, "cases": cases,
        "joint_by_gain": {str(i) + str(j): sum(a.joint == i and b.joint == j for a, b in matched)
                          for i in (0, 1) for j in (0, 1)},
        "same_gain": compare(matched),
        "both_joint_same_gain": compare([(a, b) for a, b in matched if a.joint and b.joint]),
        **{k: compare(v) for k, v in by_selector.items()},
        **{p + "_policy": compare(pairs, "baseline", "constrained") for p, pairs in within.items()},
    }
    return summary, rows


def drift(saved, device):
    pairs = [(p, device[key][path][gh]) for key, arms in saved.items()
             for path, points in arms.items() for gh, p in points.items()]
    full = [(a, b) for a, b in pairs if a.complete]
    return {
        "points": len(pairs), "joint_disagreements": sum(a.joint != b.joint for a, b in pairs),
        "shared_complete": len(full),
        "discrete_disagreements": {k: sum(a.scores[k] != b.scores[k] for a, b in full)
                                   for k in AXES if not k.endswith("_kl")},
        "change_mask_disagreements": sum(a.changes != b.changes for a, b in full),
        "max_abs_median_kl_delta": max((abs(a.scores[g + "_kl"] - b.scores[g + "_kl"])
                                        for a, b in full for g in PANELS), default=None),
    }


def run(archive_dir, device_dir, policy_file, out):
    policy = json.loads(policy_file.read_text())
    validate_limits(policy)
    saved, targets = load_archive(archive_dir)
    sources = {"saved": saved}
    if device_dir:
        sources["mps"] = load_device(device_dir, archive_dir, saved, targets)
    summary = {"policy": policy, "policy_sha256": digest(policy_file)}
    if device_dir:
        manifest = json.loads((device_dir / "device.json").read_text())
        key = str(POLICY.relative_to(ROOT))
        summary["matches_measurement_policy"] = summary["policy_sha256"] == manifest["source_sha256"][key]
    rows = []
    for grid in ("primary", "refinement"):
        panels = {name: {k: v for k, v in cells.items() if k[0] == grid}
                  for name, cells in sources.items()}
        for name, cells in panels.items():
            report, records = analyze(cells, policy)
            summary[f"{name}_{grid}"] = report
            rows.extend({"source": name, **r} for r in records)
        if device_dir:
            summary[f"drift_{grid}"] = drift(panels["saved"], panels["mps"])
    out.mkdir(parents=True, exist_ok=False)
    with (out / "candidates.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--device", type=Path)
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = run(args.archive, args.device, args.policy, args.out)
    for label, panel in results.items():
        if isinstance(panel, dict) and "coverage" in panel:
            print(label, panel["coverage"])
