"""Audit #19 without changing the registered question bank or scorer."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import one_pass_plan as p
from reuse_tools import bc, check, old, plan, previous, read
from reversal_design import DEV
from score_one_pass import transitions
from tabulate_one_pass import analyze


def shapes(bank):
    return {plan.control_shape(t) for g in ("geo", "lang") for t in bank[g]}


def check_near(data, *, include_replay=True):
    """Additional preflight for both blocks. Use the default on any *new* bank."""
    earlier = [DEV, read(plan.PAST / "matched.json"), read(plan.PAST / "policy.json"),
               read(old.PREVIOUS / "sealed.json")["bank"], read(previous.CALIBRATION),
               read(previous.OUT / "prompts.json")["bank"]]
    retired = set().union(*(shapes(bank) for bank in earlier))
    for directory in ([bc.OUT, p.OUT] if include_replay else [bc.OUT]):
        past = read(directory / "prompts.json")
        retired.update(shapes(past["primary"]["bank"]) | shapes(past["extra"]))
    for block, bank in [("primary", data["primary"]["bank"]), ("extra", data["extra"])]:
        check(not shapes(bank) & retired, "retired near shape in " + block)


def matched(rows, method):
    """Keep the original all-pairs count and show the clean-eligible denominator."""
    pairs = [r for r in rows if r["method"] in (method, "replay")]
    all_rows = transitions(pairs, "continuous", method)
    check(all(r["clean"] or not r["continuous"] for r in pairs), "ineligible retention")
    eligible = [r for r in pairs if r["clean"]]
    if eligible:
        filtered = transitions(eligible, "continuous", method)
        check(all(filtered[k] == all_rows[k] for k in ("gained", "lost", "delta")), "support drift")
        n = filtered["n"]
    else:
        n = 0
    return dict(all_rows, eligible=n)


def continuity(tables, panel):
    """Conditional description only. Neither diagnostic requires perfect continuity."""
    passing = {(r["case"], r["editor"]) for r in tables["arms"]
               if r["panel"] == panel and r["method"] == "replay" and r["passed"] and r["chain_passed"]}
    eligible = [r for r in tables["facts"] if r["panel"] == panel and r["method"] == "replay"
                and (r["case"], r["editor"]) in passing and r["clean"]]
    missed = [r for r in eligible if not r["continuous"]]
    return dict(passing=len(passing), any_miss=len({(r["case"], r["editor"]) for r in missed}),
                eligible=len(eligible), missed=len(missed), recovered=sum(r["recovered"] for r in missed))


def audit():
    check_near(read(p.OUT / "prompts.json"), include_replay=False)
    summary, tables = analyze()
    check(summary == read(p.OUT / "analysis/summary.json"), "registered table drift")
    out = {}
    for panel, strata in summary.items():
        out[panel] = {"replay_passing_both": continuity(tables, panel)}
        for editor, stats in strata.items():
            comparisons = {}
            for method, original in stats["replay_vs"].items():
                comparisons[method] = {}
                for group in bc.GROUPS:
                    rows = [r for r in tables["facts"] if r["panel"] == panel and r["group"] == group
                            and editor in ("all", r["editor"])]
                    item = matched(rows, method)
                    check(dict(original[group], eligible=stats["totals"]["replay"][group]["clean"]) == item,
                          "changed comparison")
                    comparisons[method][group] = item
            out[panel][editor] = comparisons
    return out


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
