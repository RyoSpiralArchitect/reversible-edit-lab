"""One-way calibration, state commitment and factual readout for C writing."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_guard_b as old
import run_holdout as prior
import holdout_plan as plan
from knowledge_guard import METHODS, PENALTY, SEED, protections
from reversal_design import (PANELS, ROOT, check, digest, family, label, prefixes, probes,
                             read, read_lines, save)

OUT = ROOT / "results/20261218_knowledge_protection"
LOCAL = ROOT / "work" / OUT.name
VAULT = LOCAL / "vault"
LOCK = OUT / "writes.jsonl"
MANIFEST = OUT / "manifest.json"
RAW = OUT / "observations.jsonl"
CALIBRATION = old.OUT / "prompts.json"
CONTROL = [f"{g}{i}" for g, n in PANELS.items() for i in range(n)]


def sources():
    files = [old.MANIFEST, old.LOCK, old.RAW, CALIBRATION, Path(__file__),
             ROOT / "scripts/knowledge_guard.py", OUT / "DESIGN.md"]
    check(read(old.MANIFEST)["source"] == old.sources(), "B guard source drift")
    return {str(f.relative_to(ROOT)): digest(f) for f in files}


def seal(cases, data):
    """Retire the exposed #16 bank in addition to the prior compiler history."""
    check(set(data) == {"bank", "subjects", "answers"}, "unexpected bank fields")
    bank, subjects, answers = data["bank"], data["subjects"], data["answers"]
    history = plan.inventory(dict(run=OUT.name, exclude_runs=[old.PREVIOUS.name]))
    exposed = read(CALIBRATION)
    history[1].update(map(family, plan.units(exposed)))
    for case in cases.values():
        history[1].update(map(family, probes(case, exposed)[0].values()))
    earlier = [exposed, read(old.PREVIOUS / "sealed.json")["bank"]]
    shapes = {plan.control_shape(t) for b in earlier for g in ("geo", "lang") for t in b[g]}
    check(all(plan.control_shape(t) not in shapes for g in ("geo", "lang") for t in bank[g]),
          "repeated control family")
    envelope = plan.seal(cases, bank, plan.compile_aliases(read(plan.PLAN)["aliases"]), history)
    names = [family(s.removeprefix("the ")) for s in subjects]
    check(len(names) == len(set(names)) == 12, "near subjects")
    for name, question in zip(names, bank["geo"] + bank["lang"], strict=True):
        check(plan.contains(question, name) and name not in history[0] and
              not any(plan.contains(t, name) for t in history[1]), "exposed near subject " + name)
    check(list(answers) == CONTROL, "expected 24 answer lists")
    for key, question in zip(CONTROL, bank["geo"] + bank["lang"] + bank["far"], strict=True):
        choices = answers[key]
        check(isinstance(choices, list) and choices and len(choices) == len(set(choices))
              and all(isinstance(s, str) and s.strip() == s and family(s)
                      and not plan.contains(question, s) for s in choices), "invalid answer " + key)
    return dict(envelope, subjects=subjects, answers=answers)


def register(cases, runtime):
    check(not prior.git("status", "--porcelain"), "commit the code and design first")
    path = VAULT / "prompts.json"
    check(not path.is_symlink() and path.stat().st_nlink == 1
          and prior.git("check-ignore", str(path.relative_to(ROOT))), "keep the bank private")
    envelope = seal(cases, read(path))
    check(read(old.MANIFEST)["factors"] == old.factor_files(cases), "factor drift")
    save(MANIFEST, dict(utc=prior.utc(), commit=prior.git("rev-parse", "HEAD"), sources=sources(),
                        cases=list(cases), runtime=runtime, methods=METHODS, primary="mixed",
                        penalty=PENALTY, permutation_seed=SEED, seed=7,
                        bank_sha256=digest(path), sealed=plan.fingerprint(envelope)))
    print("Registered", len(plan.arms(cases)), "arms x", len(METHODS), plan.fingerprint(envelope))


def calibration(engine, reader):
    """One reusable calibration pass on the unedited checkpoint, no outputs or labels."""
    bank = read(CALIBRATION)
    prompts = bank["geo"] + bank["lang"] + bank["far"]
    ids = [reader.tok.encode(p, add_special_tokens=False) for p in prompts]
    width = max(map(len, ids))
    batch = engine.torch.tensor([s + [reader.tok.eos_token_id] * (width - len(s)) for s in ids], device="mps")
    rows = {}

    def hook(n):
        def collect(_, args):
            x = args[0].detach().cpu().double().numpy()
            valid = [x[i, :len(tokens)] for i, tokens in enumerate(ids)]
            rows[n] = np.vstack(valid[:12]), np.vstack(valid[12:])
        return collect

    handles = []
    try:
        for name in engine.NAMES:
            layer = reader.gpu.get_submodule(name.removesuffix(".weight"))
            handles.append(layer.register_forward_pre_hook(hook(name)))
        reader.gpu.transformer(input_ids=batch, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    check(list(rows) == engine.NAMES, "calibration layer coverage")
    return rows


def lock_states(engine, reader, cases):
    anchors = calibration(engine, reader)
    decoy = read(old.MANIFEST)["decoy"]
    references = {tuple(r["arm"]): r for r in read_lines(old.LOCK)}
    key_dir = LOCAL / "keys"
    key_dir.mkdir()
    with LOCK.open("x") as stream:
        for arm in plan.arms(cases):
            case = cases[arm[0]]
            info, before, compose = engine.rebuild(arm, reader.base)
            pre = engine.sha(before)
            ref = references[arm]
            check(pre == ref["pre"] and info["updates"] == ref["updates"], "input mismatch")
            old.load_state(reader, before)
            pairs = old.factors(engine, arm)
            rows, tokens = old.capture(reader, engine.torch, list(pairs), case["B"], case["C"],
                                       cases[decoy[arm[0]]]["B"])
            check(tokens == ref["tokens"], "token drift")
            keys, details = {}, {}
            for n, (u, _) in pairs.items():
                vectors, details[n] = protections(u[:, 0], *rows[n][:2], *anchors[n])
                keys.update({method + "/" + n: v for method, v in vectors.items()})
            path = key_dir / (label(arm) + ".npz")
            with path.open("xb") as file:
                np.savez(file, **keys)
            native = compose(1, 0)
            states, metrics = {}, {}
            for method in METHODS:
                after = old.write(engine, before, pairs, keys, method)
                states[method] = engine.sha(after)
                metrics[method] = {n: old.diagnostics(*rows[n][:2], (native[n] - before[n]).numpy(),
                                                      (after[n] - before[n]).numpy()) for n in pairs}
            check(states["guard"] == ref["states"]["guard"] and engine.sha(before) == pre, "guard drift")
            engine.record(stream, dict(arm=arm, pre=pre, updates=info["updates"], keys=digest(path),
                                       rows=list(map(len, anchors[engine.NAMES[0]])), details=details,
                                       states=states, metrics=metrics))
            print("Locked", label(arm), flush=True)


def measure(engine, reader, case, bank, answers, before, pairs, keys, states):
    prompts, targets = probes(case, bank)
    encoded = {k: reader.tok.encode(p, add_special_tokens=False) for k, p in prompts.items()}
    direct = {k: reader.tok.encode(targets[k], add_special_tokens=False) for k in "BC"}
    check(all(len(t) == 1 for t in direct.values()), "single-token edits required")
    first = {k: sorted({reader.tok.encode(" " + t, add_special_tokens=False)[0] for t in words})
             for k, words in answers.items()}

    def observe(weights):
        old.load_state(reader, weights)
        output, lp = engine.generate(reader.gpu, reader.tok, encoded, targets)
        output["prefix"] = prefixes(output["text"], targets)
        output["controls"] = {k: reader.tok.decode(output["ids"][k]) for k in CONTROL}
        output["first"] = old.first_step(lp, encoded, {k: t[0] for k, t in direct.items()})
        output["answer_logmass"] = {k: lp[i, first[k]].logsumexp(0).item()
                                    for i, k in enumerate(encoded) if k in first}
        return output, lp

    clean, _ = observe(reader.base)
    control, lp = observe(before)
    repeated, again = observe(before)
    check(control == repeated and engine.torch.equal(lp, again), "nonidentical pre-C")
    points = {}
    for method in METHODS:
        weights = old.write(engine, before, pairs, keys, method)
        state = engine.sha(weights)
        check(states[method] == state, "unregistered state")
        point, post = observe(weights)
        kl = (lp.exp() * (lp - post)).sum(-1)
        point.update(state=state, kl=dict(zip(encoded, kl.tolist(), strict=True)))
        points[method] = point
    prior.verify_text(dict(before=control, points=[clean, *points.values()], targets=targets), reader.tok)
    return dict(clean=clean, before=control, points=points)


def evaluate(engine, reader, cases, manifest):
    locked = read_lines(LOCK)
    check([tuple(z["arm"]) for z in locked] == plan.arms(cases), "incomplete lock")
    path = VAULT / "prompts.json"
    check(digest(path) == manifest["bank_sha256"], "changed bank bytes")
    envelope = seal(cases, read(path))
    check(plan.fingerprint(envelope) == manifest["sealed"], "changed probes")
    save(OUT / "sealed.json", envelope)
    with RAW.open("x") as stream:
        for r in locked:
            arm = r["arm"]
            info, before, _ = engine.rebuild(arm, reader.base)
            check(r["pre"] == engine.sha(before) and info["updates"] == r["updates"], "input mismatch")
            pairs = old.factors(engine, arm)
            path = LOCAL / "keys" / (label(arm) + ".npz")
            check(digest(path) == r["keys"], "key drift")
            with np.load(path, allow_pickle=False) as data:
                keys = dict(data)
            data = measure(engine, reader, cases[arm[0]], envelope["bank"], envelope["answers"],
                           before, pairs, keys, r["states"])
            check(r["pre"] == engine.sha(before), "pre-C mutation")
            engine.record(stream, dict(arm=arm, pre=r["pre"], **data))
            print("Measured", label(arm), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("register", "write", "evaluate"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--upstream", type=Path, default=ROOT / "work/upstream")
    parser.add_argument("--guarded", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.model_dir = args.model
    if args.step == "write":
        prior.isolate(VAULT)
    cases, runtime = old.inputs()
    if args.step == "register":
        return register(cases, runtime)
    m = read(MANIFEST)
    registration = prior.original(MANIFEST)
    check(prior.git("rev-parse", registration + "^") == m["commit"], "registration ancestry")
    check(m["sources"] == sources() and read(old.MANIFEST)["factors"] == old.factor_files(cases)
          and m["cases"] == list(cases) and m["methods"] == list(METHODS), "input drift")
    if args.step == "evaluate":
        commit = prior.original(LOCK)
        check(read(OUT / "write.finished.json")["sha256"] == digest(LOCK)
              and prior.git("rev-parse", commit + "^") == registration, "lock drift")
    save(OUT / (args.step + ".started.json"), dict(utc=prior.utc(), commit=prior.git("rev-parse", "HEAD")))
    with prior.worker(args, old.CACHE, cases) as (engine, tok), engine.torch.no_grad():
        check(engine.runtime() == m["runtime"] == runtime, "runtime drift")
        reader = engine.Reader(args, tok)
        if args.step == "write":
            lock_states(engine, reader, cases)
            output = LOCK
        else:
            evaluate(engine, reader, cases, m)
            output = RAW
    save(OUT / (args.step + ".finished.json"), dict(utc=prior.utc(), sha256=digest(output)))


if __name__ == "__main__":
    main()
