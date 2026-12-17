"""Model-free checks of the registration, historical references and test schedule."""
import argparse
import json
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_c_observations import MAXIMIZE, cost
from reversal_design import (ARCHIVE, BANKS, DEV, GRID, LIMITS, OUT, PATHS, POLICY, ROOT, SELECTORS,
                             arms, cases, check, device_points, digest, gain, label, ledger, prefixes,
                             probes, read, read_lines, scheduled, violations)


def sha256(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def verify_freeze():
    manifest = read(OUT / "manifest.json")
    for f, h in manifest["inputs"].items():
        check(digest(ROOT / f) == h, "input checksum " + f)
    check(manifest["cases"] == cases() and manifest["development"] == DEV, "deployment mismatch")
    check(list(map(tuple, manifest["grid"])) == GRID and len(set(GRID)) == 36, "grid mismatch")
    frozen = read(OUT / "ledger.json")
    # JSON conversion normalizes in-memory dose tuples.
    check(frozen == json.loads(json.dumps(ledger())), "decision ledger mismatch")
    return frozen["arms"]


def verify_history(row, old):
    for k in ("ids", "text"):
        check(row["before"][k] == old["before"][k], "archive pre-C mismatch")
    index = {gain(p): p for p in old["points"]}
    check(len(index) == len(old["points"]) == len(GRID), "archive size")
    for p in row["points"]:
        check(all(p[k] == v for k, v in index[gain(p)].items()), "archive point mismatch")


def verify_rollback(records):
    original = read(ARCHIVE / "results.json")
    archived = {(r["algorithm"], r["pair"]["id"], t["C_request"]): (r["pre_B"], t["branches"])
                for r in original["rows"] for t in r["trials"]}
    check([tuple(r["arm"]) for r in records] == list(arms()), "rollback panel")
    index = {tuple(r["arm"]): r for r in records}
    trials = cases()
    for arm, r in index.items():
        key, editor, path = arm
        c = trials[key]
        check(r["base"] == original["base_state"] and r["after_a"] == r["undo_b"], "rollback failure")
        check(index[key, editor, "fresh"]["pre_full"] == r["independent"], "independent mismatch")
        if c["panel"] == "wording":
            before, after = archived[editor, c["pair"], c["relation"]]
            check(before[path]["state_digest"] == r["pre_full"] and after[path]["post_state"] == r["native_full"],
                  "historical endpoint drift")
        check(all(sha256(r[k]) for k in ("pre_full", "native_full", "after_a")) and
              set(r["updates"]) == {"B", "C"} and all(map(sha256, r["updates"].values())), "rollback digest")
    return index


def verify_choices(points, entry):
    # Recompute without using the selector or its frontier implementation.
    joint = [d for d, p in points.items() if p.joint]
    feasible = [d for d in joint if not violations(points[d], LIMITS)]
    def dominated(d):
        def signs(k):
            return [(1 if axis in MAXIMIZE else -1) * (v - points[d].scores[axis])
                    for axis, v in points[k].scores.items()]
        return any(min(diff) >= 0 and max(diff) > 0 for diff in map(signs, feasible))

    front = [d for d in feasible if not dominated(d)]
    for s, pool in zip(SELECTORS, (joint, front), strict=True):
        chosen = entry["choices"][s]
        check((tuple(chosen["dose"]) if chosen else None) == min(pool, default=None, key=cost), "selector mismatch")


def verify_row(r, targets, entry, expected):
    check(r["device"] == "mps" and r["targets"] == targets, "device or targets")
    check(sha256(r["pre"]) and r["pre"] == entry["pre"] and r["updates"] == entry["updates"], "input mismatch")
    hashes = {tuple(p["dose"]): p["state"] for p in entry["eligibility"]}
    for p in r["points"]:
        check(gain(p) in hashes and sha256(p["state"]) and hashes[gain(p)] == p["state"]
              and p["pre"] == r["pre"], "mixed state")
    for p in [r["before"], *r["points"]]:
        check(p["prefix"] == prefixes(p["text"], targets), "prefix mismatch")
    return device_points(r, targets, dict.fromkeys(expected))


def development(frozen):
    checks = verify_rollback(read_lines(OUT / "rollback.jsonl"))
    dev = {}
    trials = cases()
    filename = POLICY.parent / "device/mps.jsonl"
    check(digest(filename) == read(POLICY.parent / "device/device.json")["output_sha256"]["mps.jsonl"],
          "source manifest")
    history = {(r["algorithm"], r["pair"], r["C"], r["path"]): r for r in read_lines(filename)
               if r["grid"] == "primary"}
    for r in read_lines(OUT / "development.jsonl"):
        arm = key, editor, path = tuple(r["arm"])
        c = trials[key]
        entry = frozen[label(arm)]
        check(r["updates"] == checks[arm]["updates"], "update mismatch")
        if c["panel"] == "wording":
            check(r["source"] == "archived", "historical source")
            verify_history(r, history[editor, c["pair"], c["relation"], path])
        else:
            check(r["source"] == "live", "new source")
        points = verify_row(r, probes(c, DEV)[1], entry, GRID)
        verify_choices(points, entry)
        dev[arm] = points
    for key, editor, path in arms():
        joint = [d for d in GRID if all(dev[key, editor, p][d].joint for p in PATHS)]
        check(joint == scheduled(frozen[label((key, editor, path))], "matched"), "wrong support")
    return dev


def validate_schedule(records, frozen, name, bank):
    doses = {a: scheduled(frozen[label(a)], name) for a in arms()}
    expected = [a for a, coords in doses.items() if coords]
    check([tuple(r["arm"]) for r in records] == expected, "missing, extra or duplicate evaluation")
    trials = cases()
    results = {a: {} for a in doses}
    seen = set()
    for r in records:
        a = tuple(r["arm"])
        check(r["source"] == "live", "evaluation source")
        prompts, targets = probes(trials[a[0]], bank)
        results[a] = verify_row(r, targets, frozen[label(a)], doses[a])
        for p in r["points"]:
            key = r["pre"], p["state"], tuple(prompts.items())
            check(key not in seen, "duplicate state and reference on identical probes")
            seen.add(key)
    return results


def audit(development_only=False):
    frozen = verify_freeze()
    data = {"development": development(frozen)}
    if not development_only:
        for name in BANKS:
            path = OUT / (name + ".json")
            check(digest(path) == read(OUT / "manifest.json")["sealed"][name], "bank checksum")
            data[name] = validate_schedule(read_lines(OUT / (name + ".jsonl")), frozen, name, read(path))
    return frozen, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    frozen, data = audit(args.development_only)
    for bank, rows in data.items():
        print(bank, "arms", sum(bool(d) for d in rows.values()), "points", sum(map(len, rows.values())))
    print("verified", len(frozen), "path-specific decisions for each selector")
