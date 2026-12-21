"""Register, prepare history, commit replay states, then measure once."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import one_pass_cache as cache
import one_pass_plan as p
from guard_b import constrained_keys
from reuse_context import context_batch
from reuse_measure import Panel
from reuse_tools import (add, bc, check, digest, label, old, prior, read, read_lines, reference, worker_args)
from reversal_design import save

STEPS = {"cache": p.CACHE, "write": p.LOCK, "evaluate": p.RAW}


def verify_stage(step):
    manifest = read(p.MANIFEST)
    cases = p.verify(manifest)
    parent = prior.original(p.MANIFEST)
    check(prior.git("rev-parse", parent + "^") == manifest["commit"], "registration ancestry")
    for previous, path in STEPS.items():
        if step == previous:
            break
        commit = prior.original(path)
        check(prior.git("rev-parse", commit + "^") == parent, "wrong stage commit")
        for suffix in ("started", "finished"):
            f = p.OUT / f"{previous}.{suffix}.json"
            check(prior.original(f) == commit, "missing receipt")
        check(read(p.OUT / (previous + ".finished.json"))["sha256"] == digest(path), "stage drift")
        parent = commit
    check(prior.git("rev-parse", "HEAD") == parent and not prior.git("status", "--porcelain"),
          "unexpected changes before stage")
    return cases, manifest["runtime"]


def active(engine, reader):
    return engine.sha({n: reader.gpu.get_parameter(n).detach().cpu() for n in engine.NAMES})


def residuals(base, pre, final, inputs, first, last):
    """Fixed-input residuals on the measured rows and effective FP32 updates."""
    stats = {}
    for n, (x, t) in inputs.items():
        stats[n] = {}
        for role, pair, before, after, k in (("B", first[n], base[n], pre[n], 0),
                                            ("C", last[n], pre[n], final[n], 1)):
            desired = t[:, k:k+1] * pair[1].T
            actual = x @ (after - before).numpy()
            norm = np.linalg.norm(pair[1])
            check(norm > 0 and np.isfinite(actual).all(), "invalid response")
            stats[n][role] = dict(subject=float(np.linalg.norm((actual - desired)[t[:, k] == 1]) / norm),
                                  other=float(np.linalg.norm(actual[t[:, k] == 0]) / norm))
    return stats


def replay(engine, reader, request, b, c, a=None):
    """No access to a score, another path's factors or B-only model output."""
    old.load_state(reader, reader.base)
    base_hash = engine.sha(reader.base)
    if a is None:
        a = {n: (u, np.zeros_like(v)) for n, (u, v) in b.items()}
    calls = {"forward": 0, "lm_head": 0, "installation": 0}
    handles = []

    def count(k):
        def start(_, args):
            calls[k] += 1
        return start

    check(not engine.torch.is_grad_enabled(), "no gradients in replay")
    try:
        for key, module in (("forward", reader.gpu.transformer), ("lm_head", reader.gpu.lm_head)):
            handles.append(module.register_forward_pre_hook(count(key)))
        result, rows = context_batch(reader, engine.torch, request, a, b, c, ("single",))
        first, last = result["single"]
        pre = add(engine, reader.base, first)
        final = add(engine, pre, last)
        check(active(engine, reader) == base_hash == engine.sha(reader.base), "capture mutated weights")
        old.load_state(reader, final)
        calls["installation"] += 1
        check(active(engine, reader) == engine.sha(final), "install mismatch")
    finally:
        for h in handles:
            h.remove()
    check(calls == dict(forward=1, lm_head=0, installation=1), "pass count")
    return first, last, dict(calls=calls, residuals=residuals(
        reader.base, pre, final, rows["single"], first, last))


def baseline(engine, reader, requests, b, c, other):
    before = add(engine, reader.base, b)
    old.load_state(reader, before)
    rows, _ = old.capture(reader, engine.torch, list(c), requests["B"], requests["C"], other)
    last = {}
    for n, (u, v) in c.items():
        guard = constrained_keys(u[:, 0], *rows[n][:2])[0]["guard"]
        last[n] = guard.astype(u.dtype)[:, None], v
    return b, last, {}


def write(engine, reader, cases):
    destination = p.LOCAL / "locked"
    destination.mkdir()
    decoy = read(old.MANIFEST)["decoy"]
    refs = {tuple(r["arm"]): r for r in read_lines(bc.LOCK)}
    with p.LOCK.open("x") as stream, engine.torch.no_grad():
        for arm, entry in zip(p.arms(cases), read_lines(p.CACHE), strict=True):
            check(entry["arm"] == list(arm), "cache order")
            key = label(arm)
            name = arm[0]
            request = {k: cases[name][k] for k in "BC"}
            records, packed = {}, {}

            def record(method, first, last, info):
                pre = add(engine, reader.base, first)
                after = add(engine, pre, last)
                stats = dict(pre=engine.sha(pre), state=engine.sha(after), **info)
                if method == "guard":
                    check(stats["pre"] == entry["states"]["stale"]["pre"], "raw B drift")
                if p.panel(name) == "wording" and method in ("guard", *p.EXTRA):
                    path = "fresh" if method == "prior_fresh" else "stale"
                    ref = refs[(*arm, path)]
                    cell = "00" if method == "guard" else "11"
                    check(ref["pre"][cell[0]] == stats["pre"] and ref["states"][cell] == stats["state"],
                          "historical endpoint drift")
                packed[method + "/B/"] = first
                packed[method + "/C/"] = last
                records[method] = stats

            def source(path, tags):
                return cache.load(engine, cache.FOLDER / f"{key}.{path}.npz", entry["files"][path], tags)

            s = source("stale", "ABC")
            record("replay", *replay(engine, reader, request, s["B"], s["C"], s["A"]))
            record("without_a", *replay(engine, reader, request, s["B"], s["C"]))
            record("guard", *baseline(engine, reader, request, s["B"], s["C"], cases[decoy.get(name, name)]["B"]))
            f = source("fresh", "BC")
            record("fresh", *replay(engine, reader, request, f["B"], f["C"]))
            if p.panel(name) == "wording":
                for path in ("stale", "fresh"):
                    alt = (*arm, path)
                    data = reference(engine, alt, refs[alt])
                    record("prior_" + path, data["B1"], data["11"], {})
            checksum = cache.archive(engine, destination / (key + ".npz"), packed)
            engine.record(stream, dict(arm=arm, sources=entry["files"], factors=checksum,
                                       variants={m: records[m] for m in p.methods(name)}))
            print("write", key, flush=True)


def evaluate(engine, reader, cases):
    manifest = read(p.MANIFEST)
    path = p.VAULT / "prompts.json"
    check(digest(path) == manifest["bank_sha256"], "changed bank bytes")
    bank = read(path)
    envelope = p.seal(cases, bank)
    check(p.plan.fingerprint(envelope) == manifest["sealed"], "changed prompt or answer")
    save(p.OUT / "sealed.json", envelope)
    with p.RAW.open("x") as stream, engine.torch.no_grad():
        for arm, entry in zip(p.arms(cases), read_lines(p.LOCK), strict=True):
            name = arm[0]
            check(entry["arm"] == list(arm) and list(entry["variants"]) == list(p.methods(name)), "order")
            key = label(arm)
            panel = Panel(engine, reader, cases[name], bank)
            tags = [m + "/" + k + "/" for m in p.methods(name) for k in "BC"]
            pairs = cache.load(engine, p.LOCAL / "locked" / (key + ".npz"), entry["factors"], tags)
            clean, base_lp = panel.observe(reader.base)
            pre, final = {}, {}
            for m, record in entry["variants"].items():
                before = add(engine, reader.base, pairs[m + "/B/"])
                after = add(engine, before, pairs[m + "/C/"])
                check(engine.sha(before) == record["pre"] and engine.sha(after) == record["state"], "weight drift")
                pre[m], lp = panel.observe(before, base_lp)
                final[m], _ = panel.observe(after, base_lp, lp)
            prior.verify_text(dict(before=clean, points=[*pre.values(), *final.values()], targets=panel.targets),
                              reader.tok)
            engine.record(stream, dict(arm=arm, clean=clean, pre=pre, points=final))
            print("read", key, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("register", *STEPS))
    args = worker_args(parser)
    if args.step == "register":
        return save(p.MANIFEST, p.register())
    if args.step != "evaluate":
        prior.isolate(p.VAULT)
    cases, runtime = verify_stage(args.step)
    output = STEPS[args.step]
    save(p.OUT / (args.step + ".started.json"), dict(utc=prior.utc(), commit=prior.git("rev-parse", "HEAD")))
    with prior.worker(args, cache.FOLDER, cases) as (engine, tok):
        check(engine.runtime() == runtime, "changed environment")
        if args.step == "cache":
            cache.cache(args, engine, tok, cases)
        else:
            fn = write if args.step == "write" else evaluate
            fn(engine, engine.Reader(args, tok), cases)
    save(p.OUT / (args.step + ".finished.json"), dict(utc=prior.utc(), sha256=digest(output)))


if __name__ == "__main__":
    main()
