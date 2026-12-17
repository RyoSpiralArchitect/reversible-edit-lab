"""Model-free lock for the #13 primary grid. No test bank or scores are inputs."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_reversal import sha256, verify_choices, verify_history, verify_row
from holdout_plan import (ARCHIVE, DEV, GRID, PANELS_SIZE, PAST, POLICY, SELECTORS,
                          arms, check, fingerprint, probes, read, read_lines)
from reversal_design import LIMITS, digest, encode, gain, label, select, violations


def decision_entry(row, targets):
    """Include all eligibility failures and design-specific tie breaks."""
    entry = dict(pre=row["pre"], updates=row["updates"],
                 eligibility=[dict(dose=gain(p), state=p["state"]) for p in row["points"]])
    check([gain(p) for p in row["points"]] == GRID, "grid order or support")
    points = verify_row(row, targets, entry, GRID)
    check(all(p.complete for p in points.values()), "incomplete development")
    choices = select(points, LIMITS)
    states = {}
    for item in entry["eligibility"]:
        d = item["dose"]
        p = points[d]
        item.update(baseline=[] if p.joint else ["joint"], constrained=violations(p, LIMITS))
        states[d] = item["state"]
    entry["choices"] = {s: dict(dose=choices[s], state=states[choices[s]]) if choices[s] is not None
                        else None for s in SELECTORS}
    verify_choices(points, entry)
    return entry


def check_rollback(row, receipt, base, independent):
    check(receipt["arm"] == row["arm"] and receipt["updates"] == row["updates"], "wrong receipt")
    check(receipt["base"] == base and receipt["after_a"] == receipt["undo_b"], "rollback failure")
    check(receipt["independent"] == independent, "independent mismatch")
    if row["arm"][2] == "fresh":
        check(receipt["pre_full"] == independent, "B-only mismatch")
    check(set(receipt["updates"]) == {"B", "C"} and
          all(sha256(t) for t in [*receipt["updates"].values(), receipt["pre_full"], receipt["native_full"],
                                   receipt["after_a"], independent]), "invalid state hash")


def decisions(cases, entries):
    result = []
    for arm in arms(cases):
        c = cases[arm[0]]
        entry = entries[label(arm)]
        for selector in SELECTORS:
            pick = entry["choices"][selector]
            result.append(dict(id=label((*arm, selector)), panel=c["panel"], arm=arm,
                               selector=selector, pre=entry["pre"], choice=pick,
                               status="selected" if pick else "abstain"))
    check(Counter(r["panel"] for r in result) == PANELS_SIZE, "scheduled count")
    return result


def build(out, manifest):
    cases = manifest["cases"]
    rows = read_lines(out / "development.jsonl")
    logs = read_lines(out / "rollback.jsonl")
    for group in (rows, logs):
        check([tuple(r["arm"]) for r in group] == arms(cases), "missing or duplicate development arm")
    base = read(ARCHIVE / "results.json")["base_state"]
    old = {(r["algorithm"], r["pair"], r["C"], r["path"]): r
           for r in read_lines(POLICY.parent / "device/mps.jsonl") if r["grid"] == "primary"}
    original = {(r["algorithm"], r["pair"], r["C"]): r
                for r in read(POLICY.parent / "analysis/summary.json")["mps_primary"]["cases"]}
    endpoints = {tuple(r["arm"]): r for r in read_lines(PAST / "rollback.jsonl")}
    prior_ledger = read(PAST / "ledger.json")["arms"]
    entries, control = {}, {}
    for row, receipt in zip(rows, logs, strict=True):
        arm = key, editor, path = tuple(row["arm"])
        c = cases[key]
        check_rollback(row, receipt, base, control.setdefault((key, editor), receipt["independent"]))
        entry = decision_entry(row, probes(c, DEV)[1])
        if c["panel"] == "wording":
            ident = editor, c["pair"], c["relation"]
            check(row["source"] == "archived" and receipt == endpoints[arm], "historical endpoint drift")
            verify_history(row, old[(*ident, path)])
            prior = prior_ledger[label(arm)]
            check(json.loads(encode(entry)) == {k: prior[k] for k in entry}, "historical state or choice drift")
            for s in SELECTORS:
                pick = entry["choices"][s]
                check((list(pick["dose"]) if pick else None) == original[ident][path][s], "PR 13 choice drift")
        else:
            check(row["source"] == "live", "missing live development")
        entries[label(arm)] = entry
    inputs = {f: digest(out / f) for f in ("manifest.json", "development.jsonl", "rollback.jsonl")}
    return dict(inputs=inputs, arms=entries, decisions=decisions(cases, entries))


def verify_lock(out, manifest):
    expected = build(out, manifest)
    provided = read(out / "ledger.json")
    check(encode(provided) == encode(expected) and fingerprint(provided) == read(out / "lock.json")["ledger"],
          "ledger drift")
    return provided


def selected(entry):
    """Map equivalent selections to one state within a fixed probe set and reference."""
    states = {}
    for pick in entry["choices"].values():
        if pick:
            states.setdefault(pick["state"], tuple(pick["dose"]))
    return sorted(states.values())
