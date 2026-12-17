"""Frozen edit and probe panels for the two transfer questions. No model loads."""
import csv
from itertools import product
import json
from pathlib import Path
import re
import sys
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_c_observations import (ARCHIVE, PANELS, PATHS, POLICY, PROBES, ROOT, check,
                                 device_points, digest, gain, prefixes, read_lines)
from analyze_edit_c_pareto import select, violations

OUT = ROOT / "results/20261217_edit_reversal"
CACHE = ROOT / "work/reversal"
EDITORS = ("rome", "memit")
BANKS = ("matched", "policy")
SELECTORS = ("baseline", "constrained")
AB = {"d": "different_subjects", "c": "conflicting_targets", "r": "different_relations"}
C_REL = {"s": "same_relation", "d": "different_relation"}
CAP = "The capital of {} is"
NATIVE = "The native language of {} is"
LANG = "The primary language of {} is"


def read(path):
    return json.loads(path.read_text())


def encode(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False)


def save(path, value):
    with path.open("x") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")


REF = read(ARCHIVE / "run.json")
PROTOCOL = read(ARCHIVE / "followup_protocol.json")
GRID = list(product(PROTOCOL["gain_C"], PROTOCOL["additional_gain_B"]))
LIMITS = read(POLICY)
DEV = dict(capital=["The capital city of {} is", "{} has its capital in",
                    "The city that serves as the capital of {} is"],
           language=["The main language spoken in {} is", "People in {} primarily speak",
                     "The language most widely spoken in {} is"],
           a_capital=CAP, a_language=NATIVE, geo=PROTOCOL["near"]["geography"],
           lang=PROTOCOL["near"]["language"], far=PROTOCOL["far"])


def cases():
    rows = {}
    with (OUT / "triples.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = row["id"]
            req = {"A": NATIVE if key[0] == "r" else CAP, "B": CAP, "C": LANG if key[1] == "d" else CAP}
            check(key not in rows and (row["A"] == row["B"]) == (key[0] == "c"), key)
            rows[key] = {"panel": "new", "pair": AB[key[0]], "relation": C_REL[key[1]],
                         **{k: dict(subject=row[k], prompt=t, target_new={"str": " " + row[k + "_target"]})
                            for k, t in req.items()}}
    check(rows.keys() == {"".join(x) for x in product(AB, C_REL, "12")}, "new panel")
    for pair in REF["pairs"]:
        for rel, (_, c) in REF["C_requests"].items():
            key = "old-" + pair["id"] + "-" + rel
            rows[key] = dict(panel="wording", pair=pair["id"], relation=rel, A=pair["A"], B=pair["B"], C=c)
    return rows


def probes(case, bank):
    prompts = {k: case[k]["prompt"].format(case[k]["subject"]) for k in "BC"}
    prompts["A"] = bank["a_capital" if case["A"]["prompt"] == CAP else "a_language"].format(case["A"]["subject"])
    targets = {k: case[k]["target_new"]["str"] for k in "BCA"}
    for k in "BC":
        for i, template in enumerate(bank["capital" if case[k]["prompt"] == CAP else "language"]):
            prompts[f"{k}_para{i}"] = template.format(case[k]["subject"])
            targets[f"{k}_para{i}"] = targets[k]
    for g in PANELS:
        prompts.update({f"{g}{i}": p for i, p in enumerate(bank[g])})
    check(prompts.keys() == PROBES, "wrong panel")
    return prompts, targets


def family(s):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s).casefold()))


def preflight(banks, tok):
    known = {"spain", "canada", "charles dickens", "france", "brazil", "germany", "italy", "japan",
             "oslo", "rome", "french", "lisbon", "german", "tokyo", "berlin", "italian", "paris",
             "madrid", "ottawa", "english", "portuguese"}
    previous = {family(x) for x in REF["calibration"] + REF["contexts"] + [p[1] for p in REF["probes"]]}
    original = {(r["pair"], r["C"]): r for r in read_lines(ARCHIVE / "followup.jsonl")}
    target_ids = {}
    for key, c in cases().items():
        prompts, targets = probes(c, DEV)
        previous.update(map(family, prompts.values()))
        if c["panel"] == "new":
            sub = {family(c[k]["subject"]) for k in "ABC"}
            ans = {family(c[k]["target_new"]["str"]) for k in "ABC"}
            check(len(sub) == 3 - int(key[0] == "c") and len(ans) == 3 and sub.isdisjoint(ans), key)
            check(known.isdisjoint(sub | ans), "edit family reuse")
            known.update(sub | ans)
        else:
            r = original[c["pair"], c["relation"]]
            check(list(prompts.items()) == list(r["probes"].items()) and targets == r["targets"], key)
        for t in targets.values():
            ids = tok.encode(t, add_special_tokens=False)
            check(len(ids) == 1 and t == " " + t.strip() and tok.decode(ids) == t, t)
            target_ids[t] = ids[0]
    templates = {family(s) for t in DEV.values() for s in ([t] if isinstance(t, str) else t)}
    for name in BANKS:
        bank = banks[name]
        units = [family(s) for t in bank.values() for s in ([t] if isinstance(t, str) else t)]
        check(len(set(units)) == len(units) == 32 and templates.isdisjoint(units), "overlapping family")
        templates.update(units)
        present = set()
        for case in cases().values():
            prompts, _ = probes(case, bank)
            present.update(family(p) for k, p in prompts.items() if k not in ("B", "C"))
        check(previous.isdisjoint(present), "overlapping prompts")
        previous.update(present)
    for t in target_ids:
        check(not any(" " + family(t) + " " in " " + p + " " for p in previous), "target leakage " + t)
    return target_ids


def arms():
    for key in cases():
        for editor in EDITORS:
            for path in PATHS:
                yield key, editor, path


def label(arm):
    return ".".join(arm)


def ledger():
    """Reconstruct both frozen policies, and separately the observational support."""
    data = read_lines(OUT / "development.jsonl")
    check([tuple(r["arm"]) for r in data] == list(arms()), "missing or duplicate arm")
    old = {(r["algorithm"], r["pair"], r["C"]): r
           for r in read(POLICY.parent / "analysis/summary.json")["mps_primary"]["cases"]}
    by_arm, joint = {}, {}
    trials = cases()
    for r in data:
        arm = key, editor, path = tuple(r["arm"])
        c = trials[key]
        targets = probes(c, DEV)[1]
        points = device_points(r, targets, dict.fromkeys(GRID))
        check(r["targets"] == targets and r["device"] == "mps", "target or backend")
        for p in [r["before"], *r["points"]]:
            check(p["prefix"] == prefixes(p["text"], targets), "prefix mismatch")
        index = {gain(p): p for p in r["points"]}
        check(all(p["pre"] == r["pre"] for p in index.values()), "mixed reference")
        picks = select(points, LIMITS)
        if c["panel"] == "wording":
            expected = old[editor, c["pair"], c["relation"]][path]
            for s in SELECTORS:
                check(json.loads(encode(picks[s])) == expected[s], "historical choice drift")
        by_arm[label(arm)] = {
            "pre": r["pre"], "updates": r["updates"],
            "eligibility": [{"dose": g, "state": index[g]["state"], "baseline": [] if p.joint else ["joint"],
                             "constrained": violations(p, LIMITS)} for g, p in points.items()],
            "choices": {s: {"dose": picks[s], "state": index[picks[s]]["state"]} if picks[s] else None
                        for s in SELECTORS}}
        joint[arm] = {g for g, p in points.items() if p.joint}
    for arm, successful in joint.items():
        by_arm[label(arm)]["matched"] = sorted(successful & joint[(*arm[:2], PATHS[1 - PATHS.index(arm[2])])])
    return {"inputs": {f: digest(OUT / f) for f in ("manifest.json", "development.jsonl", "rollback.jsonl")},
            "arms": by_arm}


def scheduled(entry, name):
    if name == "matched":
        return list(map(tuple, entry["matched"]))
    check(name == "policy", "bank")
    return sorted({tuple(p["dose"]) for p in entry["choices"].values() if p})
