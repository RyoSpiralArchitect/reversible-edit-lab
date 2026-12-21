"""Model-free audit of a paired two-by-two experiment on knowledge retention."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bc_plan as design
from bc_plan import (CELLS, CONTROL, GROUPS, LOCK, MANIFEST, OUT, RAW, old, plan, previous)
from analyze_knowledge import answer
from analyze_guard_b import intrusion
from edit_c_observations import PROBES, PANELS, score, validate_ids
from reversal_design import LIMITS, check, digest, prefixes, read, read_lines, save, violations

CONTRASTS = (("00", "10"), ("01", "11"), ("00", "01"), ("10", "11"), ("00", "11"))


def receipts():
    cases, runtime = old.inputs()
    m = read(MANIFEST)
    check(m["sources"] == design.sources() and m["runtime"] == runtime and m["cases"] == list(cases)
          and m["cells"] == list(CELLS) and m["penalty"] == design.PENALTY, "design drift")
    path = OUT / "prompts.json"
    bank = read(path)
    envelope = design.seal(cases, bank)
    check(m["bank_sha256"] == digest(path) and plan.fingerprint(envelope) == m["sealed"]
          and read(OUT / "sealed.json") == envelope, "probe/answer drift")
    times = [m["utc"]]
    for step, file in (("write", LOCK), ("evaluate", RAW)):
        finished = read(OUT / f"{step}.finished.json")
        check(finished["sha256"] == digest(file), "receipt drift")
        times.extend([read(OUT / f"{step}.started.json")["utc"], finished["utc"]])
    check(all(a < b for a, b in zip(times, times[1:])), "stage order")
    data = [read_lines(file) for file in (previous.LOCK, previous.RAW, LOCK, RAW)]
    for records in data:
        check([tuple(z["arm"]) for z in records] == plan.arms(cases), "arm order or coverage")
    return cases, bank, envelope, data


def panel(z, extra=False):
    """Project to the standard 33 probes to reuse the original policy and validators."""
    def source(k):
        return "extra_" + k if extra and k in previous.CONTROL else k
    return dict(ids={k: z["ids"][source(k)] for k in PROBES}, text=z["text"])


def validate(z, targets, state, stage, decoded):
    check(z["state"] == state and z["prefix"] == prefixes(z["text"], targets), "state or label drift")
    check(set(z["ids"]) == set(CONTROL) | set(targets) and set(z["controls"]) == set(CONTROL),
          "unexpected observations")
    for extra in (False, True):
        validate_ids(panel(z, extra)["ids"])
    for k, text in {**z["controls"], **z["text"]}.items():
        check(decoded.setdefault(tuple(z["ids"][k]), text) == text, "inconsistent text")
    check(set(z["logmass"]) == set(CONTROL) and
          all(math.isfinite(x) and x <= 1e-10 for x in z["logmass"].values()), "invalid target mass")
    check(set(z["first"]) == set(targets) - {"A"} and
          all(set(a) == {"B", "C", "margin"} and all(math.isfinite(x) for x in a.values())
              for a in z["first"].values()), "invalid first step")
    for k in ("clean_kl", "kl")[:stage]:
        check(set(z[k]) == set(z["ids"]) and all(math.isfinite(x) and x >= -1e-10 for x in z[k].values()),
              "invalid KL")


def fixed_counts(initial, pre, post):
    return dict(clean=initial, before=pre, final=post, kept_B=initial * pre,
                kept_final=initial * post, continuous=initial * pre * post,
                recovered=initial * (1 - pre) * post, lost_B=initial * (1 - pre),
                lost_C=initial * pre * (1 - post), kept_from_pre=pre * post)


def score_arm(clean, pre, post, targets):
    def compare(ref, divergence):
        medians = {g: median(post[divergence][f"{g}{i}"] for i in range(n)) for g, n in PANELS.items()}
        return score(targets, panel(ref), panel(post), medians)

    incremental = compare(pre, "kl")
    whole = compare(clean, "clean_kl")
    fail, whole_fail = (violations(p, LIMITS) for p in (incremental, whole))
    p = post["prefix"]
    original = pre["prefix"]
    return dict(**incremental.scores, B_before=int(original["B"]),
                B_para_before=sum(original[f"B_para{i}"] for i in range(3)),
                B_retained=int(original["B"] and p["B"]), B_to_C=int(intrusion(post, targets)),
                B_para_to_C=sum(intrusion(post, targets, f"B_para{i}") for i in range(3)),
                C_first=int(post["first"]["C"]["margin"] > 0),
                A_present=int(p["A"]), A_pre=int(original["A"]), joint=int(incremental.joint),
                passed=int(not fail), failures=" ".join(fail),
                chain_passed=int(not whole_fail), chain_failures=" ".join(whole_fail),
                **{"chain_" + k: v for k, v in whole.scores.items() if k.endswith(("_changed", "_kl"))})


def tables(cases, bank, envelope, data):
    arms, facts, edits, decoded = [], [], [], {}
    gold = design.answers(bank)
    control_ids, base_state, drift = None, None, 0
    for ref, archived, lock, item in zip(*data, strict=True):
        name, editor, path = item["arm"]
        _, targets = design.compiled(cases[name], bank)
        clean, before, points = item["clean"], item["pre"], item["points"]
        check(lock["pre"]["0"] == ref["pre"] == archived["pre"] and lock["inputs"] == ref["updates"],
              "source mismatch")
        check(set(before) == set(lock["pre"]) == {"0", "1"} and
              set(points) == set(lock["states"]) == set(CELLS), "cell coverage")
        if control_ids is None:
            base_state = clean["state"]
            control_ids = {k: clean["ids"][k] for k in CONTROL}
        validate(clean, targets, base_state, 0, decoded)
        check(all(clean["ids"][k] == control_ids[k] for k in CONTROL), "clean denominator drift")
        for bit, z in before.items():
            validate(z, targets, lock["pre"][bit], 1, decoded)
        for cell, method in (("00", "guard"), ("01", "mixed")):
            check(lock["states"][cell] == ref["states"][method], "prior state mismatch")
            drift += sum(points[cell]["ids"][k] != archived["points"][method]["ids"][k] for k in "BC")
        drift += sum(before["0"]["ids"][k] != archived["before"]["ids"][k] for k in "BC")
        for cell in CELLS:
            z, pre = points[cell], before[cell[0]]
            validate(z, targets, lock["states"][cell], 2, decoded)
            meta = dict(case=name, editor=editor, path=path, cell=cell)
            arms.append(dict(**meta, **score_arm(clean, pre, z, targets)))
            for k in targets:
                edits.append(dict(**meta, key=k, before=int(pre["prefix"][k]), final=int(z["prefix"][k])))
            for k, choices in gold.items():
                flags = [answer(v["controls"][k], choices) for v in (clean, pre, z)]
                facts.append(dict(**meta, key=k, group="far" if k.removeprefix("extra_").startswith("far") else "near",
                                  prior14=int(bool(envelope["overlap_14"][k])), **fixed_counts(*flags),
                                  B_changed=int(pre["ids"][k] != clean["ids"][k]),
                                  C_changed=int(z["ids"][k] != pre["ids"][k]),
                                  chain_changed=int(z["ids"][k] != clean["ids"][k]),
                                  B_kl=pre["clean_kl"][k], C_kl=z["kl"][k], chain_kl=z["clean_kl"][k],
                                  B_logmass=pre["logmass"][k] - clean["logmass"][k],
                                  chain_logmass=z["logmass"][k] - clean["logmass"][k]))
    return dict(arms=arms, facts=facts, edits=edits), drift


def summarize(rows, omit):
    totals = dict(n=len(rows))
    for k in rows[0]:
        if k in omit:
            continue
        if k.endswith("failures"):
            totals[k] = dict(Counter(t for row in rows for t in row[k].split()))
        elif k.endswith(("_kl", "_logmass")):
            totals["median_" + k] = median(r[k] for r in rows)
        else:
            totals[k] = sum(r[k] for r in rows)
    return totals


META = {"case", "editor", "path", "cell", "group", "key", "prior14"}


def facts_summary(rows):
    s = summarize(rows, META)
    check(s["clean"] == s["continuous"] + s["lost_B"] + s["lost_C"]
          and s["kept_final"] == s["continuous"] + s["recovered"], "fact transitions")
    s["questions"] = len({r["key"] for r in rows if r["clean"]})
    return s


def paired(rows, metrics, keys=("case", "editor", "path")):
    groups = {}
    for r in rows:
        unit = tuple(r[k] for k in keys)
        group = groups.setdefault(unit, {})
        check(r["cell"] not in group, "duplicate paired observation")
        group[r["cell"]] = r
    check(all(set(g) == set(CELLS) for g in groups.values()), "incomplete pair")
    result = {}
    for metric in metrics:
        result[metric] = {}
        for a, b in CONTRASTS:
            change = [v[b][metric] - v[a][metric] for v in groups.values()]
            result[metric][a + "_" + b] = dict(gained=sum(d > 0 for d in change),
                                               lost=sum(d < 0 for d in change), delta=sum(change))
        result[metric]["interaction"] = sum(v["11"][metric] - v["10"][metric] - v["01"][metric]
                                             + v["00"][metric] for v in groups.values())
    return result


def group_summary(arms, facts):
    result = {}
    for cell in CELLS:
        s = summarize([r for r in arms if r["cell"] == cell], META)
        for group in GROUPS:
            s[group] = facts_summary([r for r in facts if r["group"] == group and r["cell"] == cell])
        result[cell] = s
    for g in GROUPS:
        check(len({result[c][g]["clean"] for c in CELLS}) == 1, "unequal clean denominators")
        for a, b in (("00", "01"), ("10", "11")):
            check(result[a][g]["before"] == result[b][g]["before"], "unequal pre-C denominator")
    return result


def verdict(total, drift):
    if drift:
        return {"withheld": "direct reference drift"}
    a, b = total["00"], total["11"]
    deltas = {g: b[g]["continuous"] - a[g]["continuous"] for g in GROUPS}
    enough = all(a[g]["clean"] > 0 for g in GROUPS)
    retention = min(deltas.values()) >= 0 and max(deltas.values()) > 0 if enough else None
    tests = {k: b[k] >= a[k] for k in ("B_before", "B_direct", "C_direct", "joint", "B_para", "C_para")}
    tests.update({k: b[k] <= a[k] for k in ("A_present", "B_to_C")})
    locality = (b["chain_passed"] > a["chain_passed"] and
                all(b[g]["chain_changed"] <= a[g]["chain_changed"] for g in GROUPS))
    return dict(continuous=retention, delta=deltas, edits=all(tests.values()), checks=tests,
                locality=locality, overall=retention and all(tests.values()) and locality)


def analyze():
    table, drift = tables(*receipts())
    arms, facts, edits = (table[k] for k in ("arms", "facts", "edits"))
    total = group_summary(arms, facts)
    by_path = {}
    for e, p in sorted({(r["editor"], r["path"]) for r in arms}):
        by_path[e + "_" + p] = group_summary(*[[r for r in rows if (r["editor"], r["path"]) == (e, p)]
                                              for rows in (arms, facts)])
    comparisons = dict(arms=paired(arms, ["joint", "passed", "chain_passed", "B_before", "C_direct"]))
    full = ("case", "editor", "path", "key")
    for g in GROUPS:
        comparisons[g] = paired([r for r in facts if r["group"] == g and r["clean"]],
                                ["continuous", "kept_final"], full)
    for letter in "BC":
        comparisons[letter + "_para"] = paired([r for r in edits if r["key"].startswith(letter + "_para")],
                                              ["final"], full)
    by_key = []
    for key in CONTROL:
        for cell in CELLS:
            subset = [r for r in facts if r["key"] == key and r["cell"] == cell]
            by_key.append(dict(key=key, cell=cell, prior14=subset[0]["prior14"], **facts_summary(subset)))
    result = dict(reference_drift=drift, all=total, by_editor_path=by_path, paired=comparisons,
                  verdict=verdict(total, drift))
    return result, dict(**table, questions=by_key)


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
    summary, output = analyze()
    export(args.out, summary, output)
    print(summary["reference_drift"], "reference mismatches")
    print(summary["verdict"])
