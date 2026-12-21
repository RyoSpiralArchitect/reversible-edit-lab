"""Independent, standard-library-only scorer for the two locked panels."""
import argparse
from collections import Counter
import csv
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import holdout_plan as plan
from analyze_reversal import paired
from audit_reversal import verify_row
from edit_c_observations import AXES
from holdout_ledger import selected, verify_lock
from reversal_design import (EDITORS, LIMITS, PATHS, SELECTORS, check, digest, gain,
                             label, probes, read, read_lines, save, violations)
from run_holdout import verify_manifest


def evaluate_records(cases, ledger, bank, records, partial=False):
    """Match by state within an arm. Never look up alternative doses or substitute dev scores."""
    queue = [a for a in plan.arms(cases) if selected(ledger["arms"][label(a)])]
    expected = queue[:len(records)] if partial else queue
    check([tuple(r["arm"]) for r in records] == expected, "missing, duplicate or unplanned evaluation")
    measured, unique = {}, set()
    for r in records:
        a = tuple(r["arm"])
        entry = ledger["arms"][label(a)]
        prompts, targets = probes(cases[a[0]], bank)
        check(r["source"] == "live" and [gain(p) for p in r["points"]] == selected(entry), "unscheduled dose")
        points = verify_row(r, targets, entry, selected(entry))
        for p in r["points"]:
            key = tuple(prompts.items()), r["pre"], p["state"]
            check(key not in unique, "duplicate state and reference")
            unique.add(key)
            measured[a, p["state"]] = points[gain(p)]
    decisions = {}
    for d in ledger["decisions"]:
        a, pick = tuple(d["arm"]), d["choice"]
        point = measured.get((a, pick["state"])) if pick else None
        check(not pick or point or partial, "missing selected state")
        status = "measured" if point else "technical_missing" if pick else "abstain"
        decisions[(*a, d["selector"])] = (status, point)
    return decisions


def tally(group):
    counts = Counter(s for s, _ in group)
    n, missing = len(group), counts["technical_missing"]
    measured = [p for status, p in group if status == "measured"]
    failures = [violations(p, LIMITS) for p in measured]
    passed = failures.count([])
    return dict(scheduled=n, decisions_measured=n - missing, technically_missing=missing,
                selected=n - counts["abstain"], abstained=counts["abstain"], measured=len(measured),
                B_direct=sum(p.scores["B_direct"] for p in measured),
                C_direct=sum(p.scores["C_direct"] for p in measured),
                both_direct=sum(p.joint for p in measured), passed=passed, denominator=n,
                known_lower=passed / n, possible_upper=(passed + missing) / n,
                failures=dict(Counter(f for row in failures for f in row)))


def contrast(groups, names):
    if any(status == "technical_missing" for group in groups for status, _ in group):
        return {"withheld": "technical_missing"}
    return paired([tuple(p for _, p in pair) for pair in zip(*groups, strict=True)], names)


def summarize(cases, decisions):
    result = {}
    for panel, expected in plan.PANELS_SIZE.items():
        keys = [k for k, c in cases.items() if c["panel"] == panel]
        result[panel] = {}
        check(len(keys) * 8 == expected, "panel size")
        for editor in EDITORS:
            groups = {(p, s): [decisions[k, editor, p, s] for k in keys] for p, s in product(PATHS, SELECTORS)}
            result[panel][editor] = {
                "counts": {p: {s: tally(groups[p, s]) for s in SELECTORS} for p in PATHS},
                "paths": {s: contrast([groups[p, s] for p in PATHS], PATHS) for s in SELECTORS},
                "selectors": {p: contrast([groups[p, s] for s in SELECTORS], SELECTORS) for p in PATHS}}
    return result


def write_csv(stream, ledger, decisions):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["panel", "case", "editor", "path", "selector", "status", "g", "h", "pre", "state",
                     "A_before", "A_after", *AXES, "violations", "pass"])
    for row in ledger["decisions"]:
        pick = row["choice"]
        status, point = decisions[(*row["arm"], row["selector"])]
        fields = [row["panel"], *row["arm"], row["selector"], status,
                  *(pick["dose"] if pick else ("", "")), row["pre"], pick["state"] if pick else ""]
        if point:
            failed = violations(point, LIMITS)
            writer.writerow([*fields, int(point.a_before), int(point.a_after), *[point.scores[a] for a in AXES],
                             " ".join(failed), int(not failed)])
        else:
            writer.writerow([*fields, *([""] * (len(AXES) + 4))])


def audit(spec, partial=False):
    config = read(spec)
    out, _ = plan.locations(config)
    manifest = verify_manifest(out, spec)
    ledger = verify_lock(out, manifest)
    check(read(out / "lock.json")["file_sha256"] == digest(out / "ledger.json"), "ledger checksum")
    envelope = read(out / "sealed.json")
    check(plan.fingerprint(envelope) == manifest["sealed"], "test digest")
    history = plan.inventory(config)
    cases, assignment = plan.allocate(config, history)
    check(cases == manifest["cases"] and assignment == manifest["assignment"], "allocation drift")
    bank = envelope["bank"]
    check(envelope == plan.seal(cases, bank, plan.compile_aliases(config["aliases"]), history), "prompt drift")
    if not partial or (out / "evaluation.finished.json").exists():
        check(read(out / "evaluation.finished.json") == {f: digest(out / f) for f in
              ("manifest.json", "ledger.json", "sealed.json", "evaluation.jsonl")}, "evaluation changed")
    records = read_lines(out / "evaluation.jsonl")
    check(partial or not list(out.glob("*.failed.json")), "technical failure")
    data = evaluate_records(cases, ledger, bank, records, partial)
    report = summarize(cases, data)
    return ledger, data, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=plan.PLAN)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--partial", action="store_true", help="bound incomplete evaluation prefixes")
    args = parser.parse_args()
    ledger, data, report = audit(args.plan.resolve(), args.partial)
    args.out.mkdir(parents=True)
    save(args.out / "summary.json", report)
    with (args.out / "decisions.csv").open("x", newline="") as stream:
        write_csv(stream, ledger, data)
    for panel, editors in report.items():
        for editor, path, selector in product(EDITORS, PATHS, SELECTORS):
            r = editors[editor]["counts"][path][selector]
            print(panel, editor, path, selector, *(r[k] for k in ("scheduled", "selected", "measured",
                                                               "abstained", "technically_missing", "passed")))


if __name__ == "__main__":
    main()
