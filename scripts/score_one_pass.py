"""Independent, model-free verification of the committed one-pass readout."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_bc as analysis
import one_pass_plan as p
from analyze_knowledge import answer
from reuse_tools import bc, check, digest, old, read, read_lines
from reversal_design import save


def receipts():
    m = read(p.MANIFEST)
    cases = p.verify(m)
    bank = read(p.OUT / "prompts.json")
    envelope = p.seal(cases, bank)
    check(read(p.OUT / "sealed.json") == envelope and p.plan.fingerprint(envelope) == m["sealed"]
          and m["bank_sha256"] == digest(p.OUT / "prompts.json"), "seal mismatch")
    times = [m["utc"]]
    data = []
    for step, path in (("cache", p.CACHE), ("write", p.LOCK), ("evaluate", p.RAW)):
        start, end = [read(p.OUT / f"{step}.{s}.json") for s in ("started", "finished")]
        check(end["sha256"] == digest(path), "broken receipt")
        times.extend((start["utc"], end["utc"]))
        rows = read_lines(path)
        check([tuple(z["arm"]) for z in rows] == p.arms(cases), "missing or reordered arms")
        data.append(rows)
    check(all(a < b for a, b in zip(times, times[1:])), "stage order")
    return cases, bank, data


def is_far(k):
    return k.removeprefix("extra_").startswith("far")


def validate_history(arm, hist, lock, past, ref):
    name, editor = arm
    states = hist["states"]
    known = p.panel(name) == "wording"
    check(hist["files"] == lock["sources"] and set(hist["files"]) == {"stale", "fresh"}
          and states["after_a"] == states["undo_b"] and states["base"] == states["restored"]
          and states["stale"]["pre"] == lock["variants"]["guard"]["pre"]
          and hist["fits"] == (0 if known else 5), "history mismatch")
    if known:
        for path in ("stale", "fresh"):
            prior = past[(name, editor, path)]
            check(states["base"] == prior["base"] and states["after_a"] == prior["after_a"]
                  and states[path]["before"] == prior["pre_full"] and states[path]["after"] == prior["native_full"],
                  "historical endpoints")
        for method, path, cell in (("guard", "stale", "00"), ("prior_stale", "stale", "11"),
                                   ("prior_fresh", "fresh", "11")):
            z = lock["variants"][method]
            expected = ref[(name, editor, path)]
            check(z["state"] == expected["states"][cell] and z["pre"] == expected["pre"][cell[0]],
                  "historical reference drift")
    for method in ("replay", "without_a", "fresh"):
        z = lock["variants"][method]
        check(z["calls"] == dict(forward=1, lm_head=0, installation=1), "pass count")
        layers = [f"transformer.h.{i}.mlp.c_proj.weight" for i in ([5] if editor == "rome" else [4, 5, 6])]
        check(list(z["residuals"]) == layers, "residual coverage")
        for layer in z["residuals"].values():
            check(set(layer) == {"B", "C"} and all(set(r) == {"subject", "other"}
                  and all(math.isfinite(x) and x >= 0 for x in r.values()) for r in layer.values()), "residuals")


def tables(cases, bank, data):
    past, ref, original = [{tuple(r["arm"]): r for r in read_lines(path)}
                           for path in (old.PREVIOUS / "rollback.jsonl", bc.LOCK, bc.RAW)]
    arms, edits, facts, decoded = [], [], [], {}
    controls, drift = {}, Counter()
    clean_state = data[2][0]["clean"]["state"]
    for hist, lock, r in zip(*data, strict=True):
        arm = tuple(r["arm"])
        name, editor = arm
        group = p.panel(name)
        check(r["arm"] == hist["arm"] == lock["arm"], "unmatched observations")
        validate_history(arm, hist, lock, past, ref)
        clean = r["clean"]
        _, target = bc.compiled(cases[name], bank)
        analysis.validate(clean, target, clean_state, 0, decoded)
        for k in bc.CONTROL:
            check(controls.setdefault(k, clean["ids"][k]) == clean["ids"][k], "clean support drift")
        check(tuple(r["pre"]) == tuple(r["points"]) == tuple(lock["variants"]) == p.methods(name), "variants")
        for method, schedule in lock["variants"].items():
            before, after = r["pre"][method], r["points"][method]
            analysis.validate(before, target, schedule["pre"], 1, decoded)
            analysis.validate(after, target, schedule["state"], 2, decoded)
            if group == "wording" and method in ("guard", *p.EXTRA):
                path = "fresh" if method == "prior_fresh" else "stale"
                cell = "00" if method == "guard" else "11"
                expected = original[(name, editor, path)]
                for z, old_z in ((before, expected["pre"][cell[0]]), (after, expected["points"][cell])):
                    drift[(group, editor)] += sum(z["ids"][k] != old_z["ids"][k] for k in "BC")
            key = dict(panel=group, case=name, editor=editor, method=method)
            score = analysis.score_arm(clean, before, after, target)
            arms.append(dict(**key, **score, perfect=int(score["joint"] and score["B_para"] == score["C_para"] == 3)))
            for k in target:
                edits.append(dict(**key, key=k, before=int(before["prefix"][k]), final=int(after["prefix"][k]),
                                  pre_margin=before["first"][k]["margin"] if k != "A" else None,
                                  margin=after["first"][k]["margin"] if k != "A" else None))
            for k, choices in bc.answers(bank).items():
                flags = [answer(z["controls"][k], choices) for z in (clean, before, after)]
                facts.append(dict(**key, key=k, group="far" if is_far(k) else "near",
                                  **analysis.fixed_counts(*flags),
                                  B_changed=int(before["ids"][k] != clean["ids"][k]),
                                  C_changed=int(after["ids"][k] != before["ids"][k]),
                                  chain_changed=int(after["ids"][k] != clean["ids"][k]),
                                  B_kl=before["clean_kl"][k], C_kl=after["kl"][k],
                                  chain_kl=after["clean_kl"][k]))
    return dict(arms=arms, edits=edits, facts=facts), drift


def transitions(rows, field, baseline):
    by_method = {}
    for r in rows:
        k = (r["case"], r["editor"], r.get("key"))
        scores = by_method.setdefault(r["method"], {})
        check(k not in scores, "duplicate match")
        scores[k] = r[field]
    a, b = by_method[baseline], by_method["replay"]
    check(a.keys() == b.keys(), "unpaired comparison")
    return dict(gained=sum(b[k] > v for k, v in a.items()), lost=sum(b[k] < v for k, v in a.items()),
                delta=sum(b[k] - v for k, v in a.items()), n=len(a))


def decision(totals, drift):
    if drift:
        return {"withheld": "historical reference drift"}
    a, b = totals["without_a"], totals["replay"]
    mechanism = all(b[k] > a[k] for k in ("B_para_before", "B_para"))
    strict = all(b[k] == b["n"] for k in ("joint", "passed", "chain_passed"))
    return dict(mechanism=mechanism, strict=strict,
                aggregate=analysis.verdict({"00": totals["guard"], "11": b}, 0))


def summarize(arms, edits, facts, drift):
    totals, contrasts = {}, {}
    for m in dict.fromkeys(r["method"] for r in arms):
        sub = [r for r in arms if r["method"] == m]
        s = analysis.summarize(sub, analysis.META | {"panel", "method"})
        for g in bc.GROUPS:
            selected = [r for r in facts if r["method"] == m and r["group"] == g]
            s[g] = analysis.facts_summary(selected)
            s[g]["eligible_keys"] = sorted({r["key"] for r in selected if r["clean"]})
        for letter in "BC":
            selected = [r for r in edits if r["method"] == m and r["key"].startswith(letter + "_para")]
            for field in ("pre_margin", "margin"):
                s[letter + "_" + field] = median(r[field] for r in selected)
        totals[m] = s
        if m == "replay":
            continue
        d = {k: transitions(arms, k, m) for k in ("joint", "passed", "chain_passed", "B_direct", "C_direct")}
        for letter in "BC":
            probes = [r for r in edits if r["key"].startswith(letter + "_para")]
            for phase in ("before", "final"):
                d[letter + "_" + phase] = transitions(probes, phase, m)
        for g in bc.GROUPS:
            d[g] = transitions([r for r in facts if r["group"] == g], "continuous", m)
        contrasts[m] = d
    return dict(totals=totals, replay_vs=contrasts, reference_drift=drift, verdict=decision(totals, drift))


def analyze():
    cases, bank, data = receipts()
    rows, drift = tables(cases, bank, data)
    summary = {}
    for group in ("wording", "novel"):
        summary[group] = {}
        for editor in ("all", *p.plan.EDITORS):
            subset = {k: [r for r in v if r["panel"] == group and editor in ("all", r["editor"])]
                      for k, v in rows.items()}
            changes = sum(v for (g, e), v in drift.items() if g == group and editor in ("all", e))
            summary[group][editor] = summarize(**subset, drift=changes)
    return summary, rows


def export(folder):
    summary, tables = analyze()
    folder.mkdir(parents=True)
    save(folder / "summary.json", summary)
    for k, rows in tables.items():
        with (folder / (k + ".csv")).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    for name in summary:
        print(name, summary[name]["all"]["verdict"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    export(parser.parse_args().out)
