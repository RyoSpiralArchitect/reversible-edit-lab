"""Check all locks and score the fixed directional prediction without the model."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import math
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_bc
import local_history as h
import one_pass_plan as p
from reuse_measure import counts
from reuse_tools import bc, check, digest, read, read_lines
from reversal_design import save
from score_one_pass import is_far, receipts, transitions


def is_sha(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def stages(cases):
    registration = read(h.REG)
    check(registration["protocol"] == h.protocol(cases) and is_sha(registration["commit"]), "design mismatch")
    times = [registration["utc"]]
    result = []
    for step in h.STAGES:
        path = h.OUT / (step + ".jsonl")
        start, end = [read(h.OUT / f"{step}.{k}.json") for k in ("started", "finished")]
        check(is_sha(start["commit"]) and end["sha256"] == digest(path), "broken receipt")
        times.extend([start["utc"], end["utc"]])
        rows = read_lines(path)
        check([row["arm"] for row in rows] == registration["protocol"]["order"], "arm order")
        result.append(rows)
    times = [datetime.fromisoformat(t) for t in times]
    check(all(a < b for a, b in zip(times, times[1:])), "stage order")
    return result


def validate_lock(method, lock, layers):
    check(lock["calls"] == dict(forward=1, lm_head=0, installation=1), "pass count")
    check(is_sha(lock["pre"]) and is_sha(lock["state"]), "invalid hash")
    check(list(lock["geometry"]) == list(lock["residuals"]) == layers, "layer order")
    residuals = []
    for layer in layers:
        stats = lock["geometry"][layer]
        if method == "memo":
            check(stats == {}, "unexpected memo input")
        else:
            h.validate_geometry(method, stats)
        group = lock["residuals"][layer]
        check(set(group) == {"B", "C"}, "residual coverage")
        for r in group.values():
            check(set(r) == {"subject", "other"} and
                  all(math.isfinite(v) and v >= 0 for v in r.values()), "invalid residual")
            residuals.extend(r.values())
    return max(residuals)


def validate_sources(arm, prep, compact, full, source, mate):
    n = len(h.layers(arm[1]))
    check(prep["source"] == source and prep["batch"] == list(h.SHAPE) and
          prep["payload"] == dict(A=15360*n, BC=30720*n, memo=3072*n), "wrong input payload")
    check(compact["sources"] == dict(memo_file=prep["inputs"]) and
          full["sources"] == dict(recipient=source, sibling=mate), "mispaired source")
    check(all(is_sha(k) for k in (prep["inputs"], compact["factors"], full["factors"])), "bad archive hash")
    check(tuple(compact["variants"]) == ("memo",) and tuple(full["variants"]) == h.METHODS, "bad methods")


def compare_states(checks, group, left, right):
    check(left["ids"].keys() == right["ids"].keys(), "changed question coverage")
    checks[group + "_states"] += 1
    checks[group + "_state_misses"] += int(left["state"] != right["state"])
    checks[group + "_sequences"] += len(left["ids"])
    checks[group + "_sequence_misses"] += sum(left["ids"][k] != v for k, v in right["ids"].items())


def paired_scores(subset, method):
    rows = [r for r in subset if r["method"] in (method, "replay")]
    result = {k: transitions(rows, k, method) for k in ("joint", "both", "B_direct", "C_direct")}
    for label in ("B_pre", "B_final", "C_final"):
        probes = [dict(case=r["case"], editor=r["editor"], method=r["method"], key=i,
                       hit=r[label + str(i)]) for r in rows for i in range(3)]
        result[label] = transitions(probes, "hit", method)
    return result


def summarize(rows):
    totals, contrasts = {}, {}
    for method in h.ALL:
        sub = [r for r in rows if r["method"] == method]
        check(sub, "empty stratum")
        totals[method] = dict(n=len(sub))
        for k, v in sub[0].items():
            if k.endswith(("_margin", "_kl")):
                totals[method]["median_" + k] = median(r[k] for r in sub)
            elif isinstance(v, int) and not k.endswith(("0", "1", "2")):
                totals[method][k] = sum(r[k] for r in sub)
        if method != "replay":
            contrasts[method] = paired_scores(rows, method)
    return dict(totals=totals, replay_vs=contrasts)


def decide(groups, checks, residual):
    primary = {g: {m: groups[g]["replay_vs"][m]["B_final"]["delta"] for m in h.PRIMARY}
               for g in ("wording", "novel", "conflict")}
    valid = not (checks["reference_state_misses"] or checks["reference_sequence_misses"] or residual > 1e-6)
    return dict(primary_deltas=primary, reference_and_residual_check=valid,
                directional_prediction=all(x > 0 for r in primary.values() for x in r.values()) if valid else None,
                memo_equal=not (checks["memo_state_misses"] or checks["memo_sequence_misses"]))


def analyze():
    cases, bank, (history, reference, prior) = receipts()
    gold = bc.answers(bank)
    inputs = {tuple(r["arm"]): r["files"]["stale"] for r in history}
    donor = h.donors(cases)
    checks, decoded, rows, maximum = Counter(), {}, [], 0.
    clean_ids = {}
    base = prior[0]["clean"]["state"]
    for prep, compact, full, out, ref, lock19 in zip(*stages(cases), prior, reference, strict=True):
        arm = name, editor = tuple(out["arm"])
        check(out["arm"] == ref["arm"] == lock19["arm"], "reference order")
        validate_sources(arm, prep, compact, full, inputs[arm], inputs[(donor[name], editor)])
        variants = {**full["variants"], **compact["variants"]}
        check(tuple(out["pre"]) == tuple(out["points"]) == h.ALL, "incomplete observations")
        clean = out["clean"]
        _, targets = bc.compiled(cases[name], bank)
        analyze_bc.validate(clean, targets, base, 0, decoded)
        compare_states(checks, "reference", clean, ref["clean"])
        for k in gold:
            check(clean_ids.setdefault(k, clean["ids"][k]) == clean["ids"][k], "clean support drift")
        for m, v in variants.items():
            maximum = max(maximum, validate_lock(m, v, h.layers(editor)))
            pre, post = out["pre"][m], out["points"][m]
            analyze_bc.validate(pre, targets, v["pre"], 1, decoded)
            analyze_bc.validate(post, targets, v["state"], 2, decoded)
            for phase in ("pre", "points"):
                if m in ("without_a", "replay"):
                    key = "pre" if phase == "pre" else "state"
                    check(ref[phase][m]["state"] == lock19["variants"][m][key], "broken #19 lock")
                    compare_states(checks, "reference", out[phase][m], ref[phase][m])
                if m == "memo":
                    compare_states(checks, "memo", out[phase][m], out[phase]["replay"])
            score = counts(clean, pre, post, targets, gold)
            both = score["passed"] * score["chain_passed"]
            complete = int(all(score[g + "_kept"] == score[g + "_eligible"] for g in bc.GROUPS))
            perfect = int(score["joint"] and score["B_para"] == score["C_para"] == 3)
            row = dict(panel=p.panel(name), case=name, editor=editor, pair=cases[name]["pair"],
                       relation=cases[name]["relation"], method=m, **score, both=both,
                       perfect=perfect, both_perfect=both * perfect, all_kept=complete,
                       both_kept=both * complete, both_perfect_kept=both * perfect * complete)
            for field, stage in (("B_pre", pre), ("B_final", post), ("C_final", post)):
                keys = [field[0] + "_para" + str(i) for i in range(3)]
                for i, k in enumerate(keys):
                    row[field + str(i)] = int(stage["prefix"][k])
                row[field + "_margin"] = median(stage["first"][k]["margin"] for k in keys)
            for group in bc.GROUPS:
                keys = [k for k in gold if is_far(k) == (group == "far")]
                for phase, metric in (("clean", "clean_kl"), ("incremental", "kl")):
                    row[group + "_" + phase + "_kl"] = median(post[metric][k] for k in keys)
            rows.append(row)
    check(len(rows) == 48 * len(h.ALL) and checks["reference_states"] == 240 and checks["memo_states"] == 96
          and checks["reference_sequences"] == 240 * 57 and checks["memo_sequences"] == 96 * 57, "coverage")
    groups = {"all": rows}
    for key in ("panel", "editor", "pair"):
        for value in dict.fromkeys(r[key] for r in rows):
            groups[value] = [r for r in rows if r[key] == value]
    groups["conflict"] = groups.pop("conflicting_targets")
    groups["nonconflict"] = [r for r in rows if r["pair"] != "conflicting_targets"]
    for group in ("conflict", "nonconflict"):
        for sub in ("wording", "novel", "rome", "memit"):
            groups[sub + "_" + group] = [r for r in groups[group] if sub in (r["panel"], r["editor"])]
    strata = {k: summarize(v) for k, v in groups.items()}
    return dict(checks=dict(checks), max_residual=maximum, decision=decide(strata, checks, maximum),
                strata=strata), rows


def export(path):
    result, rows = analyze()
    path.mkdir(parents=True)
    save(path / "summary.json", result)
    with (path / "arms.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(result["checks"], result["max_residual"], result["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    export(parser.parse_args().out)
