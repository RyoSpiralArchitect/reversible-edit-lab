"""Frozen factors, paired cells and disjoint factual controls for the B/C experiment."""
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_knowledge as previous
from knowledge_guard import PENALTY, normalize
from reversal_design import ROOT, check, digest, family, probes, read

plan, old, prior = previous.plan, previous.old, previous.prior
OUT = ROOT / "results/20261221_bc_protection"
LOCAL = ROOT / "work" / OUT.name
VAULT = LOCAL / "vault"
LOCK = OUT / "writes.jsonl"
RAW = OUT / "observations.jsonl"
MANIFEST = OUT / "manifest.json"
CELLS = ("00", "10", "01", "11")
CONTROL = previous.CONTROL + ["extra_" + k for k in previous.CONTROL]
GROUPS = ("near", "far")


def protect_b(key, subject, near, far):
    """Minimize the #17 objective with only B's own scalar as an equality."""
    u, x = [np.asarray(v, dtype=np.float64) for v in (key, subject)]
    if u.ndim != 1 or x.shape != u.shape or not np.isfinite([u, x]).all() or not (x @ x):
        raise ValueError("invalid B inputs")
    a = normalize(np.vstack((near, far)), len(u))
    z = a - np.outer(a @ x, x) / (x @ x)
    return u - z.T @ np.linalg.solve(z @ z.T + np.eye(len(a)) / PENALTY, a @ u)


def sources():
    check(read(previous.MANIFEST)["sources"] == previous.sources(), "prior implementation drift")
    files = [previous.MANIFEST, previous.LOCK, previous.OUT / "sealed.json", previous.OUT / "prompts.json",
             Path(__file__), ROOT / "scripts/run_bc.py", ROOT / "scripts/analyze_bc.py", OUT / "DESIGN.md"]
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def compiled(case, data):
    panel, edits = probes(case, data["primary"]["bank"])
    for g, texts in data["extra"].items():
        panel.update({f"extra_{g}{i}": text for i, text in enumerate(texts)})
    return panel, edits


def answers(data):
    return {**data["primary"]["answers"], **{"extra_" + k: v for k, v in data["extra_answers"].items()}}


def seal(cases, data):
    check(set(data) == {"primary", "extra", "extra_answers"}, "bank schema")
    primary = previous.seal(cases, data["primary"])
    extra = data["extra"]
    check(list(extra) == list(plan.PANELS) and all(len(extra[k]) == n for k, n in plan.PANELS.items()),
          "extra panel sizes")
    gold = answers(data)
    check(list(gold) == CONTROL, "answer coverage")
    exposed = read(previous.OUT / "prompts.json")
    past = plan.inventory(dict(run=OUT.name, exclude_runs=[old.PREVIOUS.name]))[1]
    for bank in (read(previous.CALIBRATION), exposed["bank"]):
        past.update(map(family, plan.units(bank)))
        for c in cases.values():
            past.update(map(family, probes(c, bank)[0].values()))
    check(not any(plan.contains(t, s) for s in data["primary"]["subjects"] for t in past),
          "exposed near subject")
    check(not set(map(family, plan.units(primary["bank"]))) & past, "exposed template")
    historical = set()
    with (plan.PAST / "triples.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            historical.update(family(row[k + "_target"]) for k in "ABC")
    active = {family(c[k]["target_new"]["str"]) for c in cases.values() for k in "ABC"}
    subjects = {family(c[k]["subject"]) for c in cases.values() for k in "ABC"}
    rendered = {}
    for key, c in cases.items():
        questions, targets = compiled(c, data)
        check(len(questions) == len(set(map(family, questions.values()))) == 57, "duplicate probe")
        check(not {family(t) for k, t in questions.items() if k not in ("B", "C")} & past, "exposed question")
        rendered[key] = plan.fingerprint((questions, targets))
    for k, choices in gold.items():
        q = questions[k]
        check(isinstance(choices, list) and choices and len(choices) == len(set(choices)) and
              all(word.strip() == word and family(word) and not plan.contains(q, word)
                  and family(word) not in active for word in choices), "answer leakage " + k)
        check(not any(plan.contains(q, word) for word in active | subjects), "edit leakage " + k)
    return dict(rendered=rendered, primary=plan.fingerprint(primary), content=plan.fingerprint(data),
                overlap_14={k: [w for w in words if family(w) in historical] for k, words in gold.items()})
