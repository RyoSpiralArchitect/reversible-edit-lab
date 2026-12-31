"""New edit families and fresh questions for the prospective replay test."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reuse_context as ctx
from reuse_tools import ROOT, bc, check, digest, old, plan, previous, prior, read
from reversal_design import CAP, DEV, LANG, family, probes

OUT = ROOT / "results/20261221_single_pass"
SPEC = ROOT / "experiments/one_pass_reuse.json"
LOCAL = ROOT / "work" / OUT.name
VAULT = LOCAL / "vault"
MANIFEST = OUT / "manifest.json"
CACHE = OUT / "cache.jsonl"
LOCK = OUT / "writes.jsonl"
RAW = OUT / "observations.jsonl"
MAIN = ("guard", "without_a", "replay", "fresh")
EXTRA = ("prior_stale", "prior_fresh")


def history():
    used, past = plan.inventory(dict(run=OUT.name, exclude_runs=[old.PREVIOUS.name]))
    prior_bank = read(bc.OUT / "prompts.json")
    knowledge = read(previous.OUT / "prompts.json")
    for bank in (read(previous.CALIBRATION), knowledge["bank"], prior_bank["primary"]["bank"]):
        past.update(map(family, plan.units(bank)))
    for names in prior_bank["extra"].values():
        past.update(map(family, names))
    for gold in (knowledge["answers"], bc.answers(prior_bank)):
        used.update(family(w) for words in gold.values() for w in words)
    past.update(family(t.format(s)) for s in ctx.BACKGROUND for t in (CAP, LANG))
    past.update(map(family, ctx.background()))
    return used, past


def aliases():
    return {**read(plan.PLAN)["aliases"], **read(SPEC)["aliases"]}


def allocate():
    known, _ = old.inputs()
    spec = read(SPEC)
    check(spec["run"] == OUT.name, "wrong study")
    fresh, assignment = plan.allocate(dict(spec, aliases=aliases()), history())
    novel = {k.replace("transfer-", "novel-"): c for k, c in fresh.items() if c["panel"] == "new"}
    check(len(novel) == len(known) == 12, "panel size")
    return {**known, **novel}, assignment


def panel(name):
    check(name.startswith(("novel-", "transfer-")), "unknown panel")
    return "novel" if name.startswith("novel-") else "wording"


def methods(name):
    return MAIN + EXTRA if panel(name) == "wording" else MAIN


def arms(cases):
    return [(name, editor) for name in cases for editor in plan.EDITORS]


def seal(cases, bank):
    envelope = bc.seal(cases, bank)
    old_bank = read(bc.OUT / "prompts.json")
    _, past = history()
    prev_primary = old_bank["primary"]["bank"]
    old_shapes = {plan.control_shape(t) for b in (prev_primary, old_bank["extra"])
                  for g in ("geo", "lang") for t in b[g]}
    primary = bank["primary"]["bank"]
    check(not any(plan.control_shape(t) in old_shapes for g in ("geo", "lang") for t in primary[g]),
          "retired near family")
    known_aliases = plan.compile_aliases(aliases())
    normalize = lambda s: known_aliases.get(family(s), family(s))
    for case in cases.values():
        for retired in (prev_primary, read(previous.CALIBRATION), DEV):
            past.update(map(family, probes(case, retired)[0].values()))
    ids = {normalize(t) for t in plan.units(primary)}
    check(len(ids) == 32 and ids.isdisjoint(normalize(t) for t in past), "used wording")
    check(not any(plan.contains(t, s) for s in bank["primary"]["subjects"] for t in past),
          "exposed control subject")
    for c in cases.values():
        questions, _ = bc.compiled(c, bank)
        check(not any(family(t) in past for k, t in questions.items() if k not in ("B", "C")),
              "retired question")
    return envelope


def sources():
    """Pin the scoring dependencies and raw comparison data as well as the writer."""
    from restore_reuse_a import HISTORY
    files = [SPEC, OUT / "DESIGN.md", HISTORY, HISTORY.parent / "history.finished.json",
             *[HISTORY.parent / f"dev{i}/development.jsonl" for i in range(1, 4)]]
    for folder in (old.PREVIOUS, old.OUT, previous.OUT, bc.OUT):
        files.append(folder / "SHA256SUMS")
        for line in (folder / "SHA256SUMS").read_text().splitlines():
            h, f = line.split(maxsplit=1)
            path = (folder / f).resolve()
            check(digest(path) == h, "reference archive drift " + f)
            files.append(path)
    files.extend(ROOT / "scripts" / (f + ".py") for f in (
        "restore_reuse_a", "reuse_tools", "reuse_context", "reuse_write", "reuse_measure",
        "develop_reuse", "one_pass_plan", "run_one_pass", "score_one_pass", "one_pass_cache",
        "guard_b", "analyze_bc", "analyze_guard_b", "analyze_knowledge", "edit_c_observations",
        "audit_edit_c_followup", "analyze_edit_c_pareto"))
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(files))}


def register():
    check(not prior.git("status", "--porcelain"), "commit the study first")
    path = VAULT / "prompts.json"
    check(not path.is_symlink() and path.stat().st_nlink == 1
          and prior.git("check-ignore", str(path.relative_to(ROOT))), "keep the bank private")
    cases, assignment = allocate()
    envelope = seal(cases, read(path))
    return dict(utc=prior.utc(), commit=prior.git("rev-parse", "HEAD"), sources=sources(), cases=cases,
                assignment=assignment, runtime=old.inputs()[1], rule="single", seed=7,
                methods=list(MAIN), extras=list(EXTRA), bank_sha256=digest(path),
                sealed=plan.fingerprint(envelope))


def verify(manifest):
    cases, assignment = allocate()
    check(manifest["sources"] == sources() and manifest["cases"] == cases and manifest["assignment"] == assignment
          and manifest["runtime"] == old.inputs()[1] and manifest["rule"] == "single" and manifest["seed"] == 7
          and manifest["methods"] == list(MAIN) and manifest["extras"] == list(EXTRA), "design drift")
    return cases
