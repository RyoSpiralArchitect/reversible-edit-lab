"""Fixed sibling histories on shared, previously unused subjects."""
from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_history as h
import one_pass_plan as p
import probe_b_wording as wording
from reuse_tools import bc, check, digest, plan, read
from reversal_design import CAP, LANG, family

OUT = p.ROOT / "results/20270101_history_twins"
SPEC = p.ROOT / "experiments/history_twins.json"
LOCAL = p.ROOT / "work" / OUT.name
VAULT = LOCAL / "vault"
REG = OUT / "registration.json"
STEPS = ("history", "compile", "addition", "compact", "write", "evaluate")
METHODS = ("without_a", "boost", "donor", "matched", "replay")
FORMS = ("capital", "language", "a_capital")


def inventory():
    used, past = p.history()
    previous = read(p.MANIFEST)["cases"]
    bank = read(p.OUT / "prompts.json")
    past.update(map(family, plan.units(bank["primary"]["bank"])))
    for c in previous.values():
        for k in "ABC":
            used.update([family(c[k]["subject"]), family(c[k]["target_new"]["str"])])
        past.update(map(family, bc.compiled(c, bank)[0].values()))
        past.update(map(family, wording.prompts(c, bank).values()))
    for frame, marker, end in wording.GRID:
        past.add(family(wording.FRAMES[frame] + f", the {marker} marking the capital points to" +
                        wording.ENDINGS[end]))
    used.update(family(t) for choices in bc.answers(bank).values() for t in choices)
    return used, past


def allocate(spec):
    check(spec["run"] == OUT.name and spec["seed"] == 20270101, "wrong study")
    aliases = plan.compile_aliases({**p.aliases(), **spec["aliases"]})
    used, past = inventory()
    seen = {aliases.get(x, x) for x in used}

    def pool(key, size):
        check(len(spec[key]) == size, "pool size")
        result = []
        for value in spec[key]:
            fid = aliases.get(family(value), family(value))
            names = {fid, *(k for k, v in aliases.items() if v == fid)}
            check(fid and value == value.strip() and fid not in seen and
                  not any(plan.contains(q, s) for s in names for q in past), "exposed family " + value)
            seen.add(fid)
            result.append(value)
        # Explicit UTF-8 ordering (no library-dependent RNG).
        return sorted(result, key=lambda x: sha256(f"{spec['seed']}/{key}/{x}".encode()).digest())

    subjects, cities, languages = pool("countries", 16), pool("cities", 28), pool("languages", 4)

    def request(name, target, template=CAP):
        return dict(subject=name, prompt=template, target_new=dict(str=" " + target))

    cases = {}
    for i in range(8):
        same = i < 4
        for j in (0, 1):
            name = f"twin-{i+1:02d}-{j+1}"
            cases[name] = dict(group=i+1, relation="same_relation" if same else "different_relation",
                               A=request(subjects[i], cities[3*i+j]), B=request(subjects[i], cities[3*i+2]),
                               C=request(subjects[i+8], cities[24+i] if same else languages[i-4],
                                         CAP if same else LANG))
    twins(cases)
    return cases


def twins(cases):
    check(len(cases) == 16 and {c["group"] for c in cases.values()} == set(range(1, 9)), "group coverage")
    mates = {}
    for name, c in cases.items():
        others = [k for k in cases if k != name and cases[k]["group"] == c["group"]]
        check(len(others) == 1, "sibling count")
        twin = cases[others[0]]
        check(c["B"] == twin["B"] and c["C"] == twin["C"] and c["relation"] == twin["relation"]
              and c["A"]["prompt"] == twin["A"]["prompt"] == c["B"]["prompt"] == CAP
              and c["A"]["subject"] == twin["A"]["subject"] == c["B"]["subject"] != c["C"]["subject"]
              and len({c[k]["target_new"]["str"] for k in "ABC"} | {twin["A"]["target_new"]["str"]}) == 4,
              "unmatched histories")
        mates[name] = others[0]
    return mates


def bank(forms):
    result = read(p.OUT / "prompts.json")
    check(set(forms) == set(FORMS) and isinstance(forms["a_capital"], str)
          and all(isinstance(forms[k], list) and len(forms[k]) == 3 for k in FORMS[:2]), "form schema")
    result["primary"]["bank"].update(forms)
    return result


def seal(cases, forms):
    data = bank(forms)
    past = inventory()[1]
    units = plan.units(forms)
    check(len(set(map(family, units))) == len(units) == 7 and all(t.count("{}") == 1 and
          not set(t.replace("{}", "")) & {"{", "}"} and family(t) not in past for t in units), "retired form")
    targets = {c[k]["target_new"]["str"].strip() for c in cases.values() for k in "ABC"}
    subjects = {c[k]["subject"] for c in cases.values() for k in "ABC"}
    check(len(targets) == 32 and len(subjects) == 16, "entity count")
    rendered, fresh = {}, set()
    for name, c in cases.items():
        prompts, labels = bc.compiled(c, data)
        check(len(prompts) == len(set(map(family, prompts.values()))) == 57, "duplicate question")
        for key, text in prompts.items():
            if key in labels:
                check(family(text) not in past, "retired edits")
                if key not in ("B", "C"):
                    fresh.add(family(text))
                check(not any(plan.contains(text, t) for t in targets), "edit answer leakage")
            else:
                check(not any(plan.contains(text, t) for t in subjects | targets), "active control overlap")
        rendered[name] = plan.fingerprint((prompts, labels))
    check(len(fresh) == 56, "unique edit renderings")
    return dict(rendered=rendered, control_bank=digest(p.OUT / "prompts.json"), forms=plan.fingerprint(forms))


def sources():
    p.verify(read(p.MANIFEST))
    check(h.sources() == read(h.REG)["protocol"]["sources"], "history writer drift")
    files = [SPEC, OUT / "DESIGN.md", h.REG, p.MANIFEST, p.OUT / "prompts.json"]
    files.extend(p.ROOT / "scripts" / (f + ".py") for f in (
        "twin_plan", "run_history_twins", "score_history_twins", "run_native_history", "probe_b_wording",
        "measure_edit_c_grid", "edit_c_pilot", "holdout_ledger", "tabulate_local_history",
        "check_history_release", "audit_native_history"))
    return {**read(p.MANIFEST)["sources"], **h.sources(),
            **{str(f.relative_to(p.ROOT)): digest(f) for f in files}}


def protocol(cases):
    return dict(sources=sources(), cases=cases, mates=twins(cases), order=[list(a) for a in p.arms(cases)],
                steps=list(STEPS), methods=list(METHODS), seed=7, runtime=read(h.REG)["runtime"])
