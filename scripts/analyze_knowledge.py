"""Model-free matched scoring of answers, edit quality and collateral changes."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_guard_b as guard
import run_knowledge as run
from audit_edit_c_followup import succeeds
from reversal_design import check, digest, probes, read, read_lines, save


def receipts():
    cases, runtime = run.old.inputs()
    m = read(run.MANIFEST)
    check(m["sources"] == run.sources() and m["runtime"] == runtime and m["cases"] == list(cases)
          and m["methods"] == list(run.METHODS) and m["primary"] == "mixed"
          and m["permutation_seed"] == run.SEED and m["penalty"] == run.PENALTY, "design drift")
    path = run.OUT / "prompts.json"
    envelope = run.seal(cases, read(path))
    check(m["bank_sha256"] == digest(path) and run.plan.fingerprint(envelope) == m["sealed"]
          and read(run.OUT / "sealed.json") == envelope, "probe/answer drift")
    times = [m["utc"]]
    for step, file in (("write", run.LOCK), ("evaluate", run.RAW)):
        finished = read(run.OUT / f"{step}.finished.json")
        check(finished["sha256"] == digest(file), "receipt drift")
        times.extend([read(run.OUT / f"{step}.started.json")["utc"], finished["utc"]])
    check(all(a < b for a, b in zip(times, times[1:])), "stage order")
    data = [read_lines(file) for file in (run.old.LOCK, run.old.RAW, run.LOCK, run.RAW)]
    for records in data:
        check([tuple(z["arm"]) for z in records] == run.plan.arms(cases), "arm order or coverage")
    return cases, envelope, data


def check_output(point, targets, state=None):
    guard.validate_output(point, targets, state)
    check(list(point["controls"]) == list(point["answer_logmass"]) == run.CONTROL,
          "incomplete control panel")
    check(all(math.isfinite(x) and x <= 1e-10 for x in point["answer_logmass"].values()),
          "invalid first-token log mass")


def answer(text, choices):
    return int(any(succeeds({"text": text}, " " + s) for s in choices))


def score_facts(clean, before, baseline, point, answers):
    for k, choices in answers.items():
        initial, pre, prior, post = [answer(z["controls"][k], choices)
                                     for z in (clean, before, baseline, point)]
        changed = int(before["ids"][k] != point["ids"][k])
        check(changed or before["controls"][k] == point["controls"][k], "token/text mismatch")
        yield dict(key=k, group="far" if k.startswith("far") else "near",
                   clean=initial, eligible=pre, correct=post, retained=pre * post, lost=pre * (1 - post),
                   gained=(1 - pre) * post, clean_eligible=initial * pre, clean_retained=initial * pre * post,
                   win=pre * post * (1 - prior), loss=pre * prior * (1 - post),
                   changed=changed, changed_retained=changed * pre * post,
                   kl=point["kl"][k], delta_logmass=point["answer_logmass"][k] - before["answer_logmass"][k])


def tables(cases, envelope, data):
    arms, facts, drift = [], [], 0
    decoded = {}
    for previous, archived, lock, item in zip(*data, strict=True):
        name, editor, path = item["arm"]
        _, targets = probes(cases[name], envelope["bank"])
        check(previous["pre"] == lock["pre"] == item["pre"] == archived["pre"] and
              previous["updates"] == lock["updates"], "input mismatch")
        check(list(lock["states"]) == list(lock["metrics"]) == list(item["points"]) == list(run.METHODS)
              and lock["states"]["guard"] == previous["states"]["guard"], "state coverage or drift")
        clean, before = item["clean"], item["before"]
        ref = item["points"]["guard"]
        check_output(clean, targets)
        check_output(before, targets)
        for old, new in ((archived["dev"]["before"], before), (archived["dev"]["points"]["guard"], ref)):
            drift += sum(old["ids"][k] != new["ids"][k] for k in "BC")
        for method, point in item["points"].items():
            check_output(point, targets, lock["states"][method])
            meta = dict(case=name, editor=editor, path=path, method=method)
            values = guard.readout(before, ref, point, targets, False)
            for key in ("cohort", "rescued", "persistent", "recovered_B_only", "other_wrong"):
                del values[key]
            values["new_A"] = int(point["prefix"]["A"] and not ref["prefix"]["A"])
            arms.append(dict(**meta, **values))
            facts.extend(dict(**meta, **row) for row in score_facts(
                clean, before, ref, point, envelope["answers"]))
        for z in (clean, before, *item["points"].values()):
            for k, text in {**z["controls"], **z["text"]}.items():
                check(decoded.setdefault(tuple(z["ids"][k]), text) == text, "inconsistent decoding")
    return arms, facts, drift


def summarize_facts(rows):
    counts = {k: sum(row[k] for row in rows) for k in (
        "clean", "eligible", "correct", "retained", "lost", "gained", "clean_eligible",
        "clean_retained", "win", "loss", "changed", "changed_retained")}
    unique = len({r["key"] for r in rows if r["eligible"]})
    check(counts["retained"] + counts["lost"] == counts["eligible"] and
          counts["retained"] + counts["gained"] == counts["correct"], "answer accounting")
    return dict(n=len(rows), eligible_questions=unique, **counts,
                median_delta_logmass=median(r["delta_logmass"] for r in rows))


def aggregate(arms, facts):
    result = {}
    for method in run.METHODS:
        group = [r for r in arms if r["method"] == method]
        totals = dict(n=len(group))
        for key in group[0]:
            if key in ("case", "editor", "path", "method"):
                continue
            if key == "failures":
                totals[key] = dict(Counter(k for r in group for k in r[key].split()))
            elif key.endswith(("_kl", "_gap", "_margin")):
                totals["median_" + key] = median(r[key] for r in group)
            else:
                totals[key] = sum(r[key] for r in group)
        for part in ("near", "far"):
            items = [r for r in facts if r["method"] == method and r["group"] == part]
            totals[part] = summarize_facts(items)
            check(len(items) == 12 * len(group) and totals[part]["changed"] == totals[part + "_changed"],
                  "inconsistent locality counts")
        result[method] = totals
    for part in ("near", "far"):
        baseline = result["guard"][part]
        for totals in result.values():
            q = totals[part]
            check(q["eligible"] == baseline["eligible"] and
                  q["retained"] - baseline["retained"] == q["win"] - q["loss"], "unpaired denominator")
    return result


def verdict(summary, drift):
    ref, primary, shuffle = (summary[k] for k in ("guard", "mixed", "shuffled"))
    if drift:
        return dict(withheld="reference drift")
    parts = ("near", "far")
    enough = all(ref[k]["eligible"] > 0 for k in parts)
    change = {k: primary[k]["retained"] - ref[k]["retained"] for k in parts}
    retention = min(change.values()) >= 0 and max(change.values()) > 0 if enough else None
    specificity = sum(primary[k]["retained"] - shuffle[k]["retained"] for k in parts) > 0 if enough else None
    edits = dict(B_retained=primary["B_retained"] == ref["B_before"] == 42,
                 B_to_C=primary["B_to_C"] == 0, A_absent_or_unchanged=primary["new_A"] == 0,
                 **{k: primary[k] >= ref[k] for k in ("C_direct", "joint", "B_para", "C_para")})
    fewer = [ref[k]["changed"] - primary[k]["changed"] for k in parts]
    locality = min(fewer) >= 0 and max(fewer) > 0 and primary["passed"] > ref["passed"]
    return dict(retention=retention, delta_retained=change, beats_shuffled=specificity,
                edits=all(edits.values()), edit_checks=edits, locality=locality,
                overall=retention and all(edits.values()) and locality)


def analyze():
    cases, envelope, data = receipts()
    arms, facts, drift = tables(cases, envelope, data)
    all_rows = aggregate(arms, facts)
    groups = {}
    for e, p in sorted({(r["editor"], r["path"]) for r in arms}):
        groups[e + "_" + p] = aggregate(*[[r for r in rows if (r["editor"], r["path"]) == (e, p)]
                                         for rows in (arms, facts)])
    by_question = [dict(key=k, method=m, **summarize_facts(
        [r for r in facts if r["key"] == k and r["method"] == m]))
        for k in run.CONTROL for m in run.METHODS]
    summary = dict(arms=len(data[2]), writes=len(arms), direct_reference_drift=drift, all=all_rows,
                   by_editor_path=groups, verdict=verdict(all_rows, drift))
    return summary, {"arms": arms, "facts": facts, "questions": by_question}


def export(folder, result, tables):
    folder.mkdir(parents=True)
    save(folder / "summary.json", result)
    for name, rows in tables.items():
        with (folder / (name + ".csv")).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary, records = analyze()
    export(args.out, summary, records)
    print(summary["direct_reference_drift"], "direct reference mismatches")
    print(summary["verdict"])
