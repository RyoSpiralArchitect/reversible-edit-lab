"""Register, commit all C writes without the new probes, then measure exactly once."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import holdout_plan as plan
import run_holdout as prior
from guard_b import METHODS, variants
from reversal_design import (DEV, ROOT, check, digest, label, prefixes, probes,
                             read, read_lines, save)

PREVIOUS = ROOT / "results/20261218_edit_c_holdout"
CACHE = ROOT / "work" / PREVIOUS.name / "factors"
OUT = ROOT / "results/20261218_guard_b"
WORK = ROOT / "work" / OUT.name
VAULT = WORK / "vault"
LOCK = OUT / "writes.jsonl"
MANIFEST = OUT / "manifest.json"
RAW = OUT / "observations.jsonl"


def inputs():
    previous = prior.verify_manifest(PREVIOUS, plan.PLAN)
    cases = {k: c for k, c in previous["cases"].items() if c["panel"] == "new"}
    check(len(cases) == 12 and previous["development"] == DEV, "unexpected cases")
    return cases, previous["runtime"]


def sources():
    files = [PREVIOUS / name for name in ("manifest.json", "sealed.json", "development.jsonl", "rollback.jsonl")]
    files += [OUT / "DESIGN.md", Path(__file__), ROOT / "scripts/guard_b.py"]
    return {str(f.relative_to(ROOT)): digest(f) for f in files}


def seal(cases, bank):
    aliases = plan.compile_aliases(read(plan.PLAN)["aliases"])
    history = plan.inventory(dict(run=OUT.name, exclude_runs=[PREVIOUS.name]))
    previous = read(PREVIOUS / "sealed.json")["bank"]
    old = {plan.control_shape(t) for g in ("geo", "lang") for t in previous[g]}
    check(all(plan.control_shape(t) not in old for g in ("geo", "lang") for t in bank[g]),
          "repeated control template")
    return plan.seal(cases, bank, aliases, history)


def factor_files(cases):
    return {f.name: digest(f) for a in plan.arms(cases) for ext in (".json", ".npz")
            for f in [CACHE / (label(a) + ext)]}


def register(cases, runtime):
    check(not prior.git("status", "--porcelain"), "commit intervention and design")
    path = VAULT / "prompts.json"
    check(not path.is_symlink() and path.stat().st_nlink == 1
          and prior.git("check-ignore", str(path.relative_to(ROOT))), "keep the bank private")
    envelope = seal(cases, read(path))
    names = list(cases)
    decoy = dict(zip(names, names[1:] + names[:1], strict=True))
    save(MANIFEST, dict(utc=prior.utc(), commit=prior.git("rev-parse", "HEAD"),
                        source=sources(), factors=factor_files(cases), runtime=runtime, seed=7,
                        cases=names, decoy=decoy, methods=METHODS, primary="guard",
                        bank_sha256=digest(path), sealed=plan.fingerprint(envelope)))
    print("Registered", len(plan.arms(cases)), "arms x", len(METHODS), "writes", plan.fingerprint(envelope))


def load_state(reader, state):
    for name, value in state.items():
        reader.gpu.get_parameter(name).copy_(value)


def capture(reader, torch, names, b, c, other):
    """One MPS forward on the three direct inputs at the exact pre-C state."""
    prompts = [req["prompt"].format(req["subject"]) for req in (b, c, other)]
    ids = [reader.tok.encode(p, add_special_tokens=False) for p in prompts]
    prefix = c["prompt"].split("{}")[0] + c["subject"]
    end = len(reader.tok.encode(prefix, add_special_tokens=False))
    check(reader.tok.decode(ids[1][:end]) == prefix and prompts[1][len(prefix):] == " is",
          "subject boundary")
    width = max(map(len, ids))
    batch = torch.tensor([seq + [reader.tok.eos_token_id] * (width - len(seq)) for seq in ids],
                         device="mps")
    rows = {}

    def hook(name):
        def collect(_, args):
            check(name not in rows, "repeated layer")
            x = args[0].detach().cpu().double().numpy()
            rows[name] = x[0, :len(ids[0])], x[1, end - 1], x[2, :len(ids[2])]
        return collect

    handles = []
    try:
        for name in names:
            module = reader.gpu.get_submodule(name.removesuffix(".weight"))
            handles.append(module.register_forward_pre_hook(hook(name)))
        reader.gpu.transformer(input_ids=batch, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    check(list(rows) == names, "missing or unordered activations")
    return rows, dict(lengths=list(map(len, ids)), subject_index=end - 1)


def factors(engine, arm):
    with np.load(CACHE / (label(arm) + ".npz"), allow_pickle=False) as data:
        pairs = {n: (data["Cright" + n], data["Cleft" + n])
                 for n in engine.NAMES if "Cright" + n in data}
    check(len(pairs) == (1 if arm[1] == "rome" else 3), "unexpected layer count")
    for u, v in pairs.values():
        check(u.shape == (3072, 1) and v.shape == (768, 1), "expected rank one")
    return pairs


def write(engine, before, pairs, keys, method):
    """Preserve the editor's output factor and its original matmul precision."""
    torch = engine.torch
    after = {n: w.clone() for n, w in before.items()}
    for n, (u, v) in pairs.items():
        key = keys[method + "/" + n].astype(u.dtype).reshape(u.shape)
        delta = (torch.from_numpy(key) @ torch.from_numpy(v).T).float()
        check(torch.isfinite(delta).all().item(), "nonfinite write")
        after[n].add_(delta)
    return after


def diagnostics(b, x, native, actual):
    """Residuals use the effective FP32 weight changes, with pre-C activations fixed."""
    def norm(a):
        return float(np.linalg.norm(a))

    def ratio(a, b):
        check(norm(b) > 0, "zero reference signal")
        return norm(a) / norm(b)

    return dict(norm_ratio=ratio(actual, native), b_residual=ratio(b @ actual, b @ native),
                c_error=ratio(x @ (actual - native), x @ native))


def make_writes(engine, reader, cases, manifest):
    key_dir = WORK / "keys"
    key_dir.mkdir()
    with LOCK.open("x") as stream:
        for arm in plan.arms(cases):
            case = cases[arm[0]]
            decoy = cases[manifest["decoy"][arm[0]]]["B"]
            info, before, compose = engine.rebuild(arm, reader.base)
            pre = engine.sha(before)
            load_state(reader, before)
            pairs = factors(engine, arm)
            rows, tokens = capture(reader, engine.torch, list(pairs), case["B"], case["C"], decoy)
            keys, ranks = {}, {}
            for n, (u, _) in pairs.items():
                vectors, ranks[n] = variants(u[:, 0], *rows[n])
                keys.update({method + "/" + n: vec for method, vec in vectors.items()})
            path = key_dir / (label(arm) + ".npz")
            with path.open("xb") as file:
                np.savez(file, **keys)
            native = compose(1, 0)
            states, metrics = {}, {}
            for method in METHODS:
                after = write(engine, before, pairs, keys, method)
                states[method] = engine.sha(after)
                metrics[method] = {n: diagnostics(*rows[n][:2], (native[n] - before[n]).numpy(),
                                                  (after[n] - before[n]).numpy()) for n in pairs}
            check(states["native"] == engine.sha(native)
                  and states["half"] == engine.sha(compose(0.5, 0)), "control drift")
            check(engine.sha(before) == pre, "pre-C mutation")
            engine.record(stream, dict(arm=arm, pre=pre, updates=info["updates"], keys=digest(path),
                                       tokens=tokens, ranks=ranks, states=states, metrics=metrics))
            print("Locked", label(arm), flush=True)


def first_step(lp, encoded, tokens):
    """B/C target log probabilities and winning margins on all B/C probes."""
    result = {}
    for i, k in enumerate(encoded):
        if k[0] not in "BC":
            continue
        top = lp[i].topk(2)
        token = tokens[k[0]]
        other = top.values[int(top.indices[0].item() == token)]
        result[k] = dict(B=lp[i, tokens["B"]].item(), C=lp[i, tokens["C"]].item(),
                         margin=(lp[i, token] - other).item())
    return result


def measure(engine, reader, case, bank, before, pairs, keys, states):
    prompts, targets = probes(case, bank)
    encoded = {k: reader.tok.encode(p, add_special_tokens=False) for k, p in prompts.items()}
    tokens = {}
    for k in "BC":
        token, = reader.tok.encode(targets[k], add_special_tokens=False)
        tokens[k] = token

    def observe(weights):
        load_state(reader, weights)
        output, lp = engine.generate(reader.gpu, reader.tok, encoded, targets)
        output["prefix"] = prefixes(output["text"], targets)
        output["first"] = first_step(lp, encoded, tokens)
        return output, lp

    control, lp = observe(before)
    repeated, again = observe(before)
    check(control == repeated and engine.torch.equal(lp, again), "nonidentical pre-C")
    points = {}
    for method in METHODS:
        weights = write(engine, before, pairs, keys, method)
        state = engine.sha(weights)
        check(states[method] == state, "unregistered state")
        point, post = observe(weights)
        kl = (lp.exp() * (lp - post)).sum(-1)
        point.update(state=state, kl=dict(zip(encoded, kl.tolist(), strict=True)))
        points[method] = point
    prior.verify_text(dict(before=control, points=list(points.values()), targets=targets), reader.tok)
    return dict(before=control, points=points)


def evaluate(engine, reader, cases, manifest):
    path = VAULT / "prompts.json"
    check(digest(path) == manifest["bank_sha256"], "changed bank bytes")
    envelope = seal(cases, read(path))
    check(plan.fingerprint(envelope) == manifest["sealed"], "changed probes")
    save(OUT / "sealed.json", envelope)
    locked = read_lines(LOCK)
    check([tuple(r["arm"]) for r in locked] == plan.arms(cases), "incomplete lock")
    with RAW.open("x") as stream:
        for r in locked:
            arm = r["arm"]
            info, before, _ = engine.rebuild(arm, reader.base)
            check(r["pre"] == engine.sha(before) and info["updates"] == r["updates"], "input mismatch")
            pairs = factors(engine, arm)
            path = WORK / "keys" / (label(arm) + ".npz")
            check(digest(path) == r["keys"], "key drift")
            with np.load(path, allow_pickle=False) as data:
                keys = dict(data)
            panels = {k: measure(engine, reader, cases[arm[0]], bank, before, pairs, keys, r["states"])
                      for k, bank in (("dev", DEV), ("wording", envelope["bank"]))}
            check(r["pre"] == engine.sha(before), "pre-C mutation")
            engine.record(stream, dict(arm=arm, pre=r["pre"], **panels))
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
    cases, runtime = inputs()
    if args.step == "register":
        return register(cases, runtime)
    m = read(MANIFEST)
    registration = prior.original(MANIFEST)
    check(prior.git("rev-parse", registration + "^") == m["commit"], "registration ancestry")
    check(m["source"] == sources() and m["factors"] == factor_files(cases)
          and m["cases"] == list(cases) and m["methods"] == list(METHODS), "input drift")
    if args.step == "evaluate":
        commit = prior.original(LOCK)
        check(read(OUT / "write.finished.json")["sha256"] == digest(LOCK)
              and prior.git("rev-parse", commit + "^") == registration, "lock drift")
    save(OUT / (args.step + ".started.json"), dict(utc=prior.utc(), commit=prior.git("rev-parse", "HEAD")))
    with prior.worker(args, CACHE, cases) as (engine, tok), engine.torch.no_grad():
        check(engine.runtime() == m["runtime"] == runtime, "runtime drift")
        reader = engine.Reader(args, tok)
        if args.step == "write":
            make_writes(engine, reader, cases, m)
            output = LOCK
        else:
            evaluate(engine, reader, cases, m)
            output = RAW
    save(OUT / (args.step + ".finished.json"), dict(utc=prior.utc(), sha256=digest(output)))


if __name__ == "__main__":
    main()
