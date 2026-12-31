"""Recheck edit texts and policy thresholds for all public development rules."""
import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_edit_c_pareto import violations
from diagnose_reuse import OUT
from edit_c_observations import AXES, PANELS, Point
from reuse_tools import bc, check, digest, old, plan, read, read_lines
from reversal_design import LIMITS, prefixes

FIELDS = ("B_before", "B_direct", "C_direct", "joint", "B_para_before", "B_para", "C_para",
          "A_present", "B_to_C", "B_para_to_C", "passed", "chain_passed",
          "near_eligible", "near_kept", "far_eligible", "far_kept", "near_delta", "far_delta")


def check_row(row, targets):
    scores = row["scores"]
    before, after = [prefixes(row[k], targets) for k in ("pre_text", "text")]
    check(scores["B_before"] == before["B"] and scores["A_pre"] == before["A"]
          and scores["B_para_before"] == sum(before[f"B_para{i}"] for i in range(3)), "pre-C mismatch")
    for letter in "BC":
        check(scores[letter + "_direct"] == after[letter]
              and scores[letter + "_para"] == sum(after[f"{letter}_para{i}"] for i in range(3)), "edit mismatch")
    check(scores["joint"] == (after["B"] and after["C"]) and scores["A_present"] == after["A"], "joint")
    for start in ("", "chain_"):
        axes = {k: scores[k] for k in AXES}
        for g in PANELS:
            for suffix in ("_kl", "_changed"):
                axes[g + suffix] = scores[start + g + suffix]
        point = Point(bool(scores["joint"]), axes, before["A"], after["A"])
        failures = violations(point, LIMITS)
        check(scores[start + "passed"] == (not failures) and scores[start + "failures"] == " ".join(failures),
              "incorrect development decision")
    return scores


def table():
    cases, _ = old.inputs()
    expected = [k for k in plan.arms(cases) if k[2] == "stale"]
    bank = read(bc.OUT / "prompts.json")
    results = []
    for trial in ("dev1", "dev2", "dev3"):
        folder = OUT / trial
        file = folder / "development.jsonl"
        spec = read(folder / "started.json")
        check(digest(file) == read(folder / "finished.json")["sha256"] and spec["panel"] == bc.OUT.name,
              "development receipt")
        rows = read_lines(file)
        check([tuple(z["arm"]) for z in rows] == expected
              and all(list(z["rules"]) == spec["rules"] for z in rows), "development coverage")
        for rule in spec["rules"]:
            values = [check_row(z["rules"][rule], bc.compiled(cases[z["arm"][0]], bank)[1])
                      for z in rows]
            results.append(dict(stage=trial, rule=rule, n=len(values),
                                **{k: sum(z[k] for z in values) for k in FIELDS}))
    check(len({z["rule"] for z in results}) == len(results) == 15, "missing development rule")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    records = table()
    with parser.parse_args().out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
