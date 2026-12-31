"""Descriptive splits, failures and engineering checks of the locked replay."""
import argparse
from collections import Counter
import csv
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import one_pass_plan as p
import score_one_pass as score
from reuse_tools import check, digest, read, read_lines
from reversal_design import save


def confirmations(locks):
    isolated = read_lines(p.OUT / "isolated.jsonl")
    dev = {tuple(r["arm"][:2]): r["rules"]["single"]
           for r in read_lines(p.ROOT / "results/20261221_reuse_diagnosis/dev3/development.jsonl")}
    same = Counter()
    residual = {"subject": [], "other": []}
    sizes = Counter()
    for r, z in zip(locks, isolated, strict=True):
        expected = r["variants"]["replay"]
        check(z["arm"] == r["arm"] and {k: v for k, v in z.items() if k not in ("batch", "arm")} == expected,
              "isolated mismatch")
        sizes[tuple(z["batch"])] += 1
        for row in z["residuals"].values():
            for value in row.values():
                for k, error in value.items():
                    residual[k].append(error)
        arm = tuple(z["arm"])
        if arm in dev:
            for k in ("pre", "state"):
                same[k] += int(dev[arm][k] == z[k])
    interrupted = read(p.OUT / "cache.interrupted.json")
    check(digest(p.ROOT / "scripts/resume_one_pass_cache.py") == interrupted["recovery_sha256"], "recovery drift")
    return dict(replicated=len(isolated), matched_development=dict(same),
                max_relative_error={k: max(v) for k, v in residual.items()},
                batch_shapes={f"{n}x{width}": count for (n, width), count in sorted(sizes.items())})


def breakdown():
    cases, bank, data = score.receipts()
    rows, _ = score.tables(cases, bank, data)
    summary = {"verification": confirmations(data[1])}
    details = []
    for group in ("wording", "novel"):
        methods = list(p.MAIN + p.EXTRA if group == "wording" else p.MAIN)
        arms = [r for r in rows["arms"] if r["panel"] == group]
        facts = [r for r in rows["facts"] if r["panel"] == group]
        edits = [r for r in rows["edits"] if r["panel"] == group]
        by_pair, by_question, by_probe, joint_gates = {}, [], {}, {}
        for pair in sorted({c["pair"] for c in cases.values()}):
            by_pair[pair] = {}
            for m in methods:
                sub = [r for r in arms if cases[r["case"]]["pair"] == pair and r["method"] == m]
                check(len(sub) == 8, "pair count")
                fields = ("B_before", "B_para_before", "B_direct", "C_direct", "B_para", "C_para",
                          "joint", "passed", "chain_passed")
                by_pair[pair][m] = {k: sum(r[k] for r in sub) for k in fields}
        for m in methods:
            sub = [r for r in arms if r["method"] == m]
            both = [r for r in sub if r["passed"] and r["chain_passed"]]
            joint_gates[m] = dict(both=len(both), perfect_and_both=sum(r["perfect"] for r in both),
                                  distinct_cases=len({r["case"] for r in both}),
                                  both_editors=sum(v == 2 for v in Counter(r["case"] for r in both).values()))
            by_probe[m] = {}
            for key in ("B", "C", *(f"{role}_para{i}" for role in "BC" for i in range(3))):
                sub = [r for r in edits if r["method"] == m and r["key"] == key]
                check(len(sub) == 24, "probe denominator")
                by_probe[m][key] = dict(before=sum(r["before"] for r in sub),
                                        final=sum(r["final"] for r in sub),
                                        boundary_miss=sum(r["margin"] > 0 and not r["final"] for r in sub),
                                        pre_margin=median(r["pre_margin"] for r in sub),
                                        final_margin=median(r["margin"] for r in sub))
            for k in p.bc.CONTROL:
                sub = [r for r in facts if r["method"] == m and r["key"] == k]
                check(len(sub) == 24 and len({r["clean"] for r in sub}) == 1, "question coverage")
                by_question.append(dict(method=m, key=k, clean=sub[0]["clean"],
                                        **{v: sum(r[v] for r in sub) for v in ("before", "final", "continuous",
                                                                              "lost_B", "lost_C", "recovered",
                                                                              "chain_changed")}))
        patterns = {}
        for letter in "BC":
            paired = {}
            for r in edits:
                if r["key"].startswith(letter + "_para") and r["method"] in p.MAIN:
                    paired.setdefault((r["case"], r["editor"], r["key"]), {})[r["method"]] = r["final"]
            check(len(paired) == 72, "unpaired probe")
            patterns[letter] = dict(Counter("".join(str(v[m]) for m in p.MAIN) for v in paired.values()))
        summary[group] = dict(by_pair=by_pair, by_question=by_question, by_probe=by_probe,
                              joint_gates=joint_gates, pattern_order=p.MAIN, paraphrase_patterns=patterns)
        for r in arms:
            if r["method"] == "replay" and not (r["passed"] and r["chain_passed"] and r["perfect"]):
                details.append(r)
    return summary, details, list(rows["arms"][0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    folder = parser.parse_args().out
    result, failures, fields = breakdown()
    save(folder / "breakdown.json", result)
    with (folder / "failures.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(failures)
