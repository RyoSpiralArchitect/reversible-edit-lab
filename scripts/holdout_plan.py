"""Compile a deterministic stimulus panel. The search interface has no test input."""
from collections import Counter
import hashlib
from itertools import product
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reversal_design as prior
from reversal_design import (AB, ARCHIVE, CAP, C_REL, DEV, EDITORS, GRID, LANG, NATIVE,
                             PANELS, PATHS, POLICY, REF, ROOT, SELECTORS, check, encode, family, probes, read, read_lines)

PLAN = ROOT / "experiments/edit_c_holdout.json"
CONTRACT = ROOT / "docs/EDIT_C_HOLDOUT.md"
PAST = prior.OUT
OLD_FILES = [ROOT / f"results/20261110_{d}/run.json" for d in
             ("gpt2", "novel_information", "factual_chain", "dependency_replay_rerun",
              "selective_replay", "selective_replay_rerun")]
FOLLOWUPS = [ARCHIVE / "followup.jsonl", ARCHIVE / "refinement/followup.jsonl"]
HISTORY = [*OLD_FILES, *FOLLOWUPS, PAST / "matched.json", PAST / "policy.json",
           PAST / "manifest.json", PAST / "triples.tsv", PAST / "development.jsonl",
           PAST / "rollback.jsonl", PAST / "ledger.json", POLICY.parent / "analysis/summary.json",
           POLICY.parent / "device/mps.jsonl", POLICY.parent / "device/device.json",
           POLICY, POLICY.parent / "DESIGN.md", ARCHIVE / "run.json", ARCHIVE / "results.json",
           ARCHIVE / "followup_protocol.json", ARCHIVE / "requirements.lock",
           ROOT / "experiments/novel_information_panel.json", ROOT / "scripts/report_xl_paraphrases.py",
           ROOT / "scripts/report_xl_key_value.py", CONTRACT]
PANELS_SIZE = {"new": 96, "wording": 48}


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def locations(plan):
    name = plan["run"]
    check(re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,63}", name), "unsafe run name")
    return ROOT / "results" / name, ROOT / "work" / name


def arms(cases):
    return list(product(cases, EDITORS, PATHS))


def compile_aliases(groups):
    aliases = {}
    for canonical, words in groups.items():
        check(isinstance(words, list), "alias list")
        for word in [canonical, *words]:
            key = family(word)
            check(key and aliases.setdefault(key, family(canonical)) == family(canonical), "ambiguous alias")
    return aliases


def earlier_runs(spec):
    runs = spec.get("exclude_runs", [])
    check(len(runs) == len(set(runs)) and spec["run"] not in runs, "invalid previous runs")
    return [locations({"run": name})[0] for name in runs]


def inventory(spec=None):
    """Only historical fixtures. Include both previously exposed test banks."""
    entities, questions = {"Italian"}, set(REF["calibration"] + REF["contexts"])
    for file in OLD_FILES + [ARCHIVE / "run.json"]:
        data = read(file)
        questions.update(data.get("contexts", []))
        questions.update(data.get("calibration", []))
        for req in data.get("history", []):
            entities.update([req["subject"], req["target_new"]["str"]])
            questions.add(req["prompt"].format(req["subject"]))
        for p in data.get("probes", []):
            if isinstance(p, dict):
                questions.add(p["prompt"])
                entities.add(p["target"])
            else:
                questions.add(p[1])
                entities.update(p[2] if isinstance(p[2], list) else [p[2]])
        if file == OLD_FILES[0]:
            for prompt, answer in data["cases"]:
                questions.add(prompt)
                entities.add(answer)
    for f in FOLLOWUPS:
        for record in read_lines(f):
            questions.update(record["probes"].values())
            entities.update(record["targets"].values())
    for script in ("report_xl_paraphrases", "report_xl_key_value"):
        source = (ROOT / "scripts" / (script + ".py")).read_text()
        questions.update(re.findall(r'"([^"\n]+\{\}[^"\n]*)"', source))
    for item in read(ROOT / "experiments/novel_information_panel.json")["cases"]:
        entities.update([item["subject"], item["target_new"]["str"]])
    for c in prior.cases().values():
        for k in "ABC":
            entities.update([c[k]["subject"], c[k]["target_new"]["str"]])
        for bank in [DEV, read(PAST / "matched.json"), read(PAST / "policy.json")]:
            questions.update(probes(c, bank)[0].values())
            questions.update(units(bank))
        for k in "ABC":
            prompt = c[k]["prompt"].format(c[k]["subject"])
            questions.update(t.format(prompt) for t in REF["contexts"])
    for folder in earlier_runs(spec) if spec else []:
        past = read(folder / "manifest.json")
        exposed = read(folder / "sealed.json")
        check(fingerprint(exposed) == past["sealed"], "prior bank hash")
        questions.update(units(exposed["bank"]))
        for c in past["cases"].values():
            questions.update(probes(c, exposed["bank"])[0].values())
            questions.update(probes(c, past["development"])[0].values())
            for k in "ABC":
                entities.update([c[k]["subject"], c[k]["target_new"]["str"]])
    return {family(s) for s in entities}, {family(s) for s in questions if family(s)}


def units(bank):
    return [s for values in bank.values() for s in (values if isinstance(values, list) else [values])]


def contains(text, phrase):
    return f" {family(phrase)} " in f" {family(text)} "


def allocate(plan, history):
    """Sample without replacement from manually reviewed relation-specific pools."""
    aliases = compile_aliases(plan["aliases"])
    used, past_questions = history
    seen = {aliases.get(s, s) for s in used}
    rejected, assigned, pools = [], {}, {}
    for kind in ("countries", "authors", "cities", "languages"):
        allowed = []
        for word in plan[kind]:
            raw = family(word)
            fid = aliases.get(raw, raw)
            check(raw and word == word.strip() and "{" not in word and "}" not in word, "invalid entity")
            names = {raw, fid, *(k for k, v in aliases.items() if v == fid)}
            old = fid in seen or any(contains(q, text) for text in names for q in past_questions)
            if old:
                rejected.append(dict(pool=kind, candidate=word, family=fid, reason="used_or_alias"))
                continue
            seen.add(fid)
            assigned[word] = dict(pool=kind, family=fid)
            allowed.append(word)
        pools[kind] = sorted(allowed, key=lambda x: fingerprint([plan["seed"], kind, x]))

    def take(kind):
        check(pools[kind], "insufficient disjoint " + kind)
        return pools[kind].pop()

    def request(subject, template):
        target = take("cities" if template == CAP else "languages")
        return dict(subject=subject, prompt=template, target_new={"str": " " + target})

    cases = {}
    for a, c, rep in product(AB, C_REL, "12"):
        key = f"transfer-{a}{c}{rep}"
        author = a == "r"
        left = take("authors" if author else "countries")
        cases[key] = dict(panel="new", pair=AB[a], relation=C_REL[c],
                          A=request(left, NATIVE if author else CAP),
                          B=request(left if a == "c" else take("countries"), CAP),
                          C=request(take("countries"), LANG if c == "d" else CAP))
    for k, row in prior.cases().items():
        if row["panel"] == "wording":
            cases[k] = row
    return cases, {"rejected": rejected, "families": assigned, "unused": pools}


def control_shape(text):
    """Collapse internal place names in the English control fixtures."""
    return family(re.sub(r"(?<= )[A-Z][a-z]+(?: [A-Z][a-z]+)*", "{}", text))


def bank_ids(bank, aliases):
    check(set(bank) == set(DEV), "bank schema")
    for k in bank:
        if k.startswith("a_"):
            check(isinstance(bank[k], str), "A probe")
        else:
            check(isinstance(bank[k], list) and len(bank[k]) == PANELS.get(k, 3), "probe count")
        for s in ([bank[k]] if k.startswith("a_") else bank[k]):
            check(isinstance(s, str) and family(s) and s.count("{}") == int(k not in PANELS)
                  and not re.search("[{}]", s.replace("{}", "")), "invalid template")
    names = [aliases.get(family(t), family(t)) for t in units(bank)]
    check(len(set(names)) == 32, "duplicate prompt family")
    return names


def seal(cases, bank, aliases, history):
    """Only this preflight and the post-lock verifier may inspect new prompts."""
    _, previous = history
    ids = bank_ids(bank, aliases)
    past_shapes = {control_shape(s) for b in (DEV, read(PAST / "matched.json"), read(PAST / "policy.json"))
                   for group in ("geo", "lang") for s in b[group]}
    check(all(control_shape(s) not in past_shapes for g in ("geo", "lang") for s in bank[g]),
          "used control template")
    excluded = {aliases.get(t, t) for t in previous}
    questions, answers, controls = set(), set(), set()
    for c in cases.values():
        dev, targets = probes(c, DEV)
        held, _ = probes(c, bank)
        check(list(dev) == list(held), "probe order")
        check(len(set(map(family, held.values()))) == len(held), "duplicate rendered probe")
        excluded.update(family(t) for t in dev.values())
        excluded.update(family(t.format(c[k]["prompt"].format(c[k]["subject"])))
                        for k in "ABC" for t in REF["contexts"])
        questions.update(family(t) for k, t in held.items() if k not in ("B", "C"))
        answers.update(map(family, targets.values()))
        controls.update(family(held[f"{g}{i}"]) for g, n in PANELS.items() for i in range(n))
    check(excluded.isdisjoint(ids) and excluded.isdisjoint(questions), "used template or prompt")
    answers.update(aliases.get(t, t) for t in list(answers))
    leaks = answers | {k for k, v in aliases.items() if v in answers}
    check(not any(contains(p, t) for t in leaks for p in questions | excluded if p), "target leakage")
    subjects = {family(c[k]["subject"]) for c in cases.values() for k in "ABC"}
    subjects.update(aliases.get(t, t) for t in list(subjects))
    subjects.update(k for k, v in aliases.items() if v in subjects)
    check(not any(contains(p, s) for p in controls for s in subjects), "subject in control")
    return {"bank": bank, "family_ids": ids,
            "rendered_sha256": {k: fingerprint(probes(c, bank)) for k, c in cases.items()}}


def compile_plan(plan, bank, tok):
    history = inventory(plan)
    cases, assignment = allocate(plan, history)
    counts = Counter(cases[a[0]]["panel"] for a in arms(cases) for _ in SELECTORS)
    check(counts == PANELS_SIZE, "panel sizes")
    targets = {}
    for c in cases.values():
        for k in "ABC":
            t = c[k]["target_new"]["str"]
            ids = tok.encode(t, add_special_tokens=False)
            check(t == " " + t.strip() and len(ids) == 1 and tok.decode(ids) == t, "not single token " + t)
            targets[t] = ids[0]
    envelope = seal(cases, bank, compile_aliases(plan["aliases"]), history)
    return dict(cases=cases, assignment=assignment, target_ids=targets, panels=dict(counts),
                development_family_ids=list(map(family, units(DEV))),
                development_rendered={k: fingerprint(probes(c, DEV)) for k, c in cases.items()},
                prior_inventory=fingerprint([sorted(group) for group in history]),
                development=DEV, grid=GRID, sealed=fingerprint(envelope),
                probe_order=list(probes(next(iter(cases.values())), DEV)[0])), envelope
