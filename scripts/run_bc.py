"""One-way B x C protection study. Commit the paired states before opening the bank."""
import argparse
from contextlib import redirect_stdout
import importlib
from pathlib import Path
import sys
import types

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bc_plan as design
from bc_plan import (CELLS, CONTROL, LOCAL, LOCK, MANIFEST, OUT, RAW, VAULT, old, plan, previous, prior)
from knowledge_guard import protections
from reversal_design import REF, ROOT, check, digest, label, prefixes, read, read_lines, save


def register(cases, runtime):
    check(not prior.git("status", "--porcelain"), "commit the design and scorer first")
    path = VAULT / "prompts.json"
    check(not path.is_symlink() and path.stat().st_nlink == 1
          and prior.git("check-ignore", str(path.relative_to(ROOT))), "keep the bank private")
    envelope = design.seal(cases, read(path))
    check(read(old.MANIFEST)["factors"] == old.factor_files(cases), "source factors changed")
    save(MANIFEST, dict(utc=prior.utc(), commit=prior.git("rev-parse", "HEAD"), sources=design.sources(),
                        cases=list(cases), runtime=runtime, cells=CELLS, penalty=design.PENALTY,
                        seed=7, bank_sha256=digest(path), sealed=plan.fingerprint(envelope)))
    print("Registered", len(plan.arms(cases)), "arms x 4 cells", plan.fingerprint(envelope))


def c_editor(args, engine, tok):
    """CPU adapter for the same pinned upstream editors and covariance as #15."""
    torch = engine.torch
    model = engine.load_model(args)
    sys.path.insert(0, str(args.upstream.resolve()))
    stats = types.ModuleType("rome.layer_stats")

    def disabled(*args, **kwargs):
        raise RuntimeError("no external covariance")

    stats.layer_stats = disabled
    sys.modules["rome.layer_stats"] = stats
    rm = importlib.import_module("rome.rome_main")
    cu = importlib.import_module("rome.compute_u")
    mm = importlib.import_module("memit.memit_main")
    rm.CONTEXT_TEMPLATES_CACHE = REF["contexts"]
    mm.CONTEXT_TEMPLATES_CACHE = [REF["contexts"]]
    rh = rm.ROMEHyperParams(**REF["hparams"]["rome"])
    mh = mm.MEMITHyperParams(**REF["hparams"]["memit"])
    cov = {}
    for n in engine.NAMES:
        name = n.removesuffix(".weight")
        chunks = []

        def capture(_, inputs, output):
            chunks.append(inputs[0].detach().reshape(-1, 3072).double())

        handle = model.get_submodule(name).register_forward_hook(capture)
        try:
            with torch.no_grad():
                for text in REF["calibration"]:
                    model(**tok(text, return_tensors="pt"), use_cache=False)
        finally:
            handle.remove()
        x = torch.cat(chunks)
        c = x.T @ x / len(x)
        c += .01 * float(c.diag().mean()) * torch.eye(3072, dtype=torch.float64)
        check(engine.tensor_digest(c.numpy()) == REF["covariance"][name], "covariance drift")
        cov[name] = c
    inv = {n: torch.linalg.inv(c).float() for n, c in cov.items()}
    cu.get_inv_cov = lambda model, tok, name, *args: inv[name]
    mm.get_cov = lambda model, tok, name, *args, **kwargs: cov[name]

    def fit(arm, request, before):
        with torch.no_grad():
            for n, t in before.items():
                model.get_parameter(n).copy_(t)
        initial = engine.sha(model.state_dict())
        torch.manual_seed(7)
        with (LOCAL / "factors" / (label(arm) + ".log")).open("x") as stream, redirect_stdout(stream):
            if arm[1] == "rome":
                result = rm.execute_rome(model, tok, request, rh)
            else:
                result = mm.execute_memit(model, tok, [request], mh)
        check(engine.sha(model.state_dict()) == initial, "C optimizer changed the input model")
        return {n: (u.detach().numpy().reshape(3072, 1).copy(), v.detach().numpy().reshape(768, 1).copy())
                for n, (u, v) in result.items()}

    return fit


def add(engine, before, pairs):
    return old.write(engine, before, pairs, {"key/" + n: u for n, (u, _) in pairs.items()}, "key")


def pack(pairs, tag):
    return {tag + side + n: value for n, values in pairs.items()
            for side, value in zip(("u", "v"), values, strict=True)}


def unpack(engine, data, tag):
    pairs = {n: (data[tag + "u" + n], data[tag + "v" + n])
             for n in engine.NAMES if tag + "u" + n in data}
    check(pairs and all(u.shape == (3072, 1) and v.shape == (768, 1) for u, v in pairs.values()), "factors")
    return pairs


def lock_states(args, engine, reader, cases):
    (LOCAL / "factors").mkdir()
    with engine.torch.no_grad():
        anchors = previous.calibration(engine, reader)
    fit = c_editor(args, engine, reader.tok)
    decoy = read(old.MANIFEST)["decoy"]
    refs = {tuple(r["arm"]): r for r in read_lines(previous.LOCK)}
    with LOCK.open("x") as stream:
        for arm in plan.arms(cases):
            case = cases[arm[0]]
            ref = refs[arm]
            other = cases[decoy[arm[0]]]["B"]
            info, raw_b, _ = engine.rebuild(arm, reader.base)
            check(engine.sha(raw_b) == ref["pre"] and info["updates"] == ref["updates"], "input drift")
            with np.load(old.CACHE / (label(arm) + ".npz"), allow_pickle=False) as data:
                b = {n: (data["Bright" + n], data["Bleft" + n])
                     for n in engine.NAMES if "Bright" + n in data}
            with engine.torch.no_grad():
                old.load_state(reader, reader.base)
                first, _ = old.capture(reader, engine.torch, list(b), case["B"], case["B"], other)
            protected = {}
            for n, (u, v) in b.items():
                key = design.protect_b(u[:, 0], first[n][1], *anchors[n])
                protected[n] = key.astype(u.dtype)[:, None], v
            new_b = add(engine, reader.base, protected)
            check(engine.sha(new_b) != ref["pre"], "no B intervention")
            data = pack(protected, "B1")
            pre, raw_states, states, residuals = {}, {}, {}, {}
            for bit, before in (("0", raw_b), ("1", new_b)):
                pre[bit] = engine.sha(before)
                pairs = old.factors(engine, arm) if bit == "0" else fit(arm, case["C"], before)
                check(set(pairs) == set(b), "layer mismatch")
                data.update(pack(pairs, "raw" + bit))
                native = add(engine, before, pairs)
                raw_states[bit] = engine.sha(native)
                with engine.torch.no_grad():
                    old.load_state(reader, before)
                    rows, _ = old.capture(reader, engine.torch, list(pairs), case["B"], case["C"], other)
                variants = {n: protections(u[:, 0], *rows[n][:2], *anchors[n])[0]
                            for n, (u, _) in pairs.items()}
                for flag, method in (("0", "guard"), ("1", "mixed")):
                    cell = bit + flag
                    updated = {n: (variants[n][method].astype(u.dtype)[:, None], v) for n, (u, v) in pairs.items()}
                    after = add(engine, before, updated)
                    states[cell] = engine.sha(after)
                    data.update(pack(updated, cell))
                    if bit == "0":
                        check(states[cell] == ref["states"][method], "reference write drift")
                    residuals[cell] = {n: old.diagnostics(*rows[n][:2], (native[n] - before[n]).numpy(),
                                                         (after[n] - before[n]).numpy()) for n in pairs}
                check(pre[bit] == engine.sha(before), "pre-C mutation")
            path = LOCAL / "factors" / (label(arm) + ".npz")
            with path.open("xb") as f:
                np.savez(f, **data)
            engine.record(stream, dict(arm=arm, factors=digest(path), inputs=info["updates"], pre=pre,
                                       native=raw_states, states=states, residuals=residuals))
            print("Locked", label(arm), flush=True)


def measure(reader, engine, case, bank, both, data, lock):
    prompts, targets = design.compiled(case, bank)
    tok = reader.tok
    encoded = {k: tok.encode(q, add_special_tokens=False) for k, q in prompts.items()}
    direct = {k: tok.encode(targets[k], add_special_tokens=False) for k in "BC"}
    check(all(len(t) == 1 for t in direct.values()), "single-token edit targets")
    answers = design.answers(bank)
    first = {k: sorted({tok.encode(" " + t, add_special_tokens=False)[0] for t in words})
             for k, words in answers.items()}

    def observe(weights):
        old.load_state(reader, weights)
        z, lp = engine.generate(reader.gpu, tok, encoded, targets)
        z["prefix"] = prefixes(z["text"], targets)
        z["controls"] = {k: tok.decode(z["ids"][k]) for k in CONTROL}
        z["first"] = old.first_step(lp, encoded, {k: t[0] for k, t in direct.items()})
        z["logmass"] = {k: lp[i, first[k]].logsumexp(0).item()
                        for i, k in enumerate(encoded) if k in first}
        z["state"] = engine.sha(weights)
        return z, lp

    def divergence(pre, post):
        return dict(zip(encoded, (pre.exp() * (pre - post)).sum(-1).tolist(), strict=True))

    clean, base_lp = observe(reader.base)
    pre, points = {}, {}
    for bit, before in both.items():
        z, lp = observe(before)
        again, repeat_lp = observe(before)
        check(z == again and engine.torch.equal(lp, repeat_lp), "nonidentical pre-C")
        check(z["state"] == lock["pre"][bit], "unexpected B state")
        z["clean_kl"] = divergence(base_lp, lp)
        pre[bit] = z
        pairs = unpack(engine, data, "raw" + bit)
        check(engine.sha(add(engine, before, pairs)) == lock["native"][bit], "raw C drift")
        for flag in ("0", "1"):
            cell = bit + flag
            factors = unpack(engine, data, cell)
            check(factors.keys() == pairs.keys() and
                  all(np.array_equal(v, pairs[n][1]) for n, (_, v) in factors.items()), "C output factor drift")
            weights = add(engine, before, factors)
            check(engine.sha(weights) == lock["states"][cell], "unregistered write")
            out, post = observe(weights)
            out["kl"] = divergence(lp, post)
            out["clean_kl"] = divergence(base_lp, post)
            points[cell] = out
    prior.verify_text(dict(before=clean, points=[*pre.values(), *points.values()], targets=targets), tok)
    return dict(arm=lock["arm"], clean=clean, pre=pre, points=points)


def evaluate(engine, reader, cases, manifest):
    locked = read_lines(LOCK)
    check([tuple(z["arm"]) for z in locked] == plan.arms(cases), "incomplete lock")
    path = VAULT / "prompts.json"
    check(digest(path) == manifest["bank_sha256"], "changed bank bytes")
    bank = read(path)
    envelope = design.seal(cases, bank)
    check(plan.fingerprint(envelope) == manifest["sealed"], "changed probes")
    save(OUT / "sealed.json", envelope)
    with RAW.open("x") as stream, engine.torch.no_grad():
        for r in locked:
            arm = r["arm"]
            info, before, _ = engine.rebuild(arm, reader.base)
            check(info["updates"] == r["inputs"], "input mismatch")
            path = LOCAL / "factors" / (label(arm) + ".npz")
            check(digest(path) == r["factors"], "factor drift")
            with np.load(path, allow_pickle=False) as file:
                data = dict(file)
            both = {"0": before, "1": add(engine, reader.base, unpack(engine, data, "B1"))}
            engine.record(stream, measure(reader, engine, cases[arm[0]], bank, both, data, r))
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
    check(m["sources"] == design.sources() and read(old.MANIFEST)["factors"] == old.factor_files(cases)
          and m["cases"] == list(cases) and m["cells"] == list(CELLS), "input drift")
    if args.step == "evaluate":
        commit = prior.original(LOCK)
        check(read(OUT / "write.finished.json")["sha256"] == digest(LOCK)
              and prior.git("rev-parse", commit + "^") == registration, "lock drift")
    save(OUT / (args.step + ".started.json"), dict(utc=prior.utc(), commit=prior.git("rev-parse", "HEAD")))
    with prior.worker(args, old.CACHE, cases) as (engine, tok):
        check(engine.runtime() == m["runtime"] == runtime, "runtime drift")
        reader = engine.Reader(args, tok)
        if args.step == "write":
            lock_states(args, engine, reader, cases)
            output = LOCK
        else:
            evaluate(engine, reader, cases, m)
            output = RAW
    save(OUT / (args.step + ".finished.json"), dict(utc=prior.utc(), sha256=digest(output)))


if __name__ == "__main__":
    main()
