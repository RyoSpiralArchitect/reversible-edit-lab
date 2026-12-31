"""Commit two alternative histories and lock all outputs before opening new edit forms."""
import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_history as h
import one_pass_cache as cache
import one_pass_plan as p
import run_bc
import run_native_history as native
import twin_plan as t
from reuse_measure import Panel
from reuse_tools import add, bc, check, digest, label, prior, read, read_lines, worker_args
from reversal_design import save


def archive(stage):
    return t.OUT / (stage + ".jsonl")


def file(stage, arm):
    return t.LOCAL / stage / (label(arm) + ".npz")


def table(stage):
    return {tuple(r["arm"]): r for r in read_lines(archive(stage))}


def protect(compact):
    if not compact:
        prior.isolate(t.VAULT)
        return
    folders = [t.VAULT, t.LOCAL / "history", t.LOCAL / "factors"]
    if "--guarded" not in sys.argv:
        scope = " ".join(f"(subpath {json.dumps(str(f.resolve()))})" for f in folders)
        policy = "(version 1)(allow default)(deny file-read* file-write* " + scope + ")"
        os.execv("/usr/bin/sandbox-exec", ["sandbox-exec", "-p", policy, sys.executable,
                                          "-I", *sys.argv, "--guarded"])
    for f in (t.VAULT / "prompts.json", file("history", ("twin-01-1", "rome")),
              t.LOCAL / "factors" / "twin-01-1.rome.A.log"):
        try:
            with f.open("rb"):
                raise RuntimeError("compact writer has forbidden input")
        except PermissionError:
            continue


def register(args, cases):
    path = t.VAULT / "prompts.json"
    check(not path.is_symlink() and path.stat().st_nlink == 1
          and prior.git("check-ignore", str(path.relative_to(p.ROOT))), "keep new edit forms private")
    envelope = t.seal(cases, read(path))
    protocol = t.protocol(cases)
    with prior.worker(args, t.LOCAL, cases) as (engine, tok):
        check(engine.runtime() == protocol["runtime"], "worker drift")
        for c in cases.values():
            for k in "ABC":
                s = c[k]["target_new"]["str"]
                ids = tok.encode(s, add_special_tokens=False)
                check(len(ids) == 1 and tok.decode(ids) == s, "target is not a single token")
            edits, anchors = p.ctx.prompts(tok, {k: c[k] for k in "BC"}, True)
            batch = [ids for ids, _ in edits] + anchors
            check((len(batch), max(map(len, batch))) == h.SHAPE, "changed writer layout")
    save(t.REG, dict(commit=prior.git("rev-parse", "HEAD"), utc=prior.utc(), protocol=protocol,
                     prompts_sha256=digest(path), sealed=t.plan.fingerprint(envelope)))


def stage(step, cases):
    reg = read(t.REG)
    check(reg["protocol"] == t.protocol(cases), "source or case drift")
    parent = prior.original(t.REG)
    check(prior.git("rev-parse", parent + "^") == reg["commit"], "registration ancestry")
    for previous in t.STEPS[:t.STEPS.index(step)]:
        path = archive(previous)
        start, end = [t.OUT / f"{previous}.{s}.json" for s in ("started", "finished")]
        commit = prior.original(path)
        check(prior.git("rev-parse", commit + "^") == parent == read(start)["commit"]
              and prior.original(start) == prior.original(end) == commit and read(end)["sha256"] == digest(path)
              and [r["arm"] for r in read_lines(path)] == reg["protocol"]["order"], "wrong predecessor")
        parent = commit
    check(prior.git("rev-parse", "HEAD") == parent, "unexpected stage")
    return reg


def fit_stage(args, engine, tok, cases, stream, first):
    # The log folder is shared by the two CPU stages, with non-overlapping suffixes.
    if first:
        (t.LOCAL / "factors").mkdir()
    base = engine.load_model(args).state_dict()
    weights = {n: base[n] for n in engine.NAMES}

    def full(data):
        return engine.sha({**base, **data})

    history = {} if first else table("history")
    with patch.object(run_bc, "LOCAL", t.LOCAL):
        fit = run_bc.c_editor(args, engine, tok)
        for arm in p.arms(cases):
            case = cases[arm[0]]
            if first:
                a = fit((*arm, "A"), case["A"], weights)
                after_a = add(engine, weights, a)
                b = fit((*arm, "AB"), case["B"], after_a)
                after_ab = add(engine, after_a, b)
                back_a = cache.undo(engine, after_a, after_ab, b)
                restored = cache.undo(engine, weights, back_a, a)
                states = dict(base=full(weights), after_a=full(after_a), after_ab=full(after_ab),
                              undo_b=full(back_a), restored=full(restored))
                check(states["base"] == states["restored"] and states["after_a"] == states["undo_b"],
                      "restoration mismatch")
                pairs = dict(A=a, B=b)
                suffixes = ("A", "AB")
            else:
                check(full(weights) == history[arm]["states"]["restored"], "restored input drift")
                b = cache.load(engine, file("history", arm), history[arm]["factors"], "AB")["B"]
                before = add(engine, weights, b)
                c = fit((*arm, "C"), case["C"], before)
                states = dict(base=full(weights), pre=full(before), after_c=full(add(engine, before, c)))
                pairs = dict(B=b, C=c)
                suffixes = ("C",)
            check(all(list(z) == h.layers(arm[1]) and all(col.dtype == h.original_dtype(arm[1])
                      for pair in z.values() for col in pair) for z in pairs.values()), "factor layout")
            logs = {k: digest(t.LOCAL / "factors" / (label((*arm, k)) + ".log")) for k in suffixes}
            checksum = cache.archive(engine, file(args.step, arm), pairs)
            engine.record(stream, dict(arm=arm, states=states, factors=checksum, logs=logs))
            print(args.step, label(arm), flush=True)


def compile_all(engine, reader, cases, stream):
    check(not (t.LOCAL / "addition").exists(), "unexpected prior C fit")
    history = table("history")
    for arm in p.arms(cases):
        source = history[arm]["factors"]
        ab = cache.load(engine, file("history", arm), source, "AB")
        request = {k: cases[arm[0]]["B"][k] for k in ("prompt", "subject")}
        vector = native.compile_native(engine, reader, request, ab["A"], ab["B"])
        out = file("compile", arm)
        with out.open("xb") as f:
            np.savez(f, **vector)
        engine.record(stream, dict(arm=arm, history=source, vectors=digest(out),
                                   payload=sum(v.nbytes for v in vector.values())))
        print("compile", label(arm), flush=True)


def write(engine, reader, cases, stream, compact):
    addition = table("addition")
    history, vectors = table("history"), table("compile")
    mates = t.twins(cases)
    for arm in p.arms(cases):
        name, editor = arm
        source = addition[arm]["factors"]
        data = cache.load(engine, file("addition", arm), source, "BC")
        b, c = data["B"], data["C"]
        request = {k: cases[name][k] for k in "BC"}
        if compact:
            checksum = vectors[arm]["vectors"]
            path = file("compile", arm)
            check(digest(path) == checksum, "changed memo")
            with np.load(path, allow_pickle=False) as archive_:
                memo = dict(archive_)
            info = native.apply_native(engine, reader, request, b, c, memo)
            engine.record(stream, dict(arm=arm, inputs=source, vectors=checksum, **info))
        else:
            mate = (mates[name], editor)
            own, other = (cache.load(engine, file("history", k), history[k]["factors"], "AB")
                          for k in (arm, mate))
            check(all(np.array_equal(x, y) for n in b for x, y in zip(own["B"][n], b[n], strict=True)),
                  "recipient B changed")
            variants, pairs = {}, {}
            for m in t.METHODS:
                left, right, info = h.write_one(engine, reader, request, m, b, c, a=own["A"], other=other["A"])
                pre = add(engine, reader.base, left)
                variants[m] = dict(pre=engine.sha(pre), state=engine.sha(add(engine, pre, right)), **info)
                pairs[m + "/B/"], pairs[m + "/C/"] = left, right
            checksum = cache.archive(engine, file("write", arm), pairs)
            engine.record(stream, dict(arm=arm, inputs=source, recipient=history[arm]["factors"],
                                       twin=history[mate]["factors"], factors=checksum, variants=variants))
        print("compact" if compact else "write", label(arm), flush=True)


def evaluate(engine, reader, cases, stream):
    reg = read(t.REG)
    path = t.VAULT / "prompts.json"
    check(digest(path) == reg["prompts_sha256"], "question file drift")
    forms = read(path)
    envelope = t.seal(cases, forms)
    check(t.plan.fingerprint(envelope) == reg["sealed"], "stimulus drift")
    with (t.OUT / "questions.json").open("xb") as f:
        f.write(path.read_bytes())
    data = t.bank(forms)
    locked = table("write")
    for arm in p.arms(cases):
        panel = Panel(engine, reader, cases[arm[0]], data)
        row = locked[arm]
        tags = [m + "/" + k + "/" for m in t.METHODS for k in "BC"]
        pairs = cache.load(engine, file("write", arm), row["factors"], tags)
        clean, base_lp = panel.observe(reader.base)
        pre, points = {}, {}
        check(tuple(row["variants"]) == t.METHODS, "method coverage")
        for m, lock in row["variants"].items():
            before = add(engine, reader.base, pairs[m + "/B/"])
            final = add(engine, before, pairs[m + "/C/"])
            check(engine.sha(before) == lock["pre"] and engine.sha(final) == lock["state"], "weight drift")
            pre[m], lp = panel.observe(before, base_lp)
            points[m], _ = panel.observe(final, base_lp, lp)
        for z in [clean, *pre.values(), *points.values()]:
            check({k: reader.tok.decode(ids) for k, ids in z["ids"].items()} ==
                  {**z["text"], **z["controls"]}, "token mismatch")
        engine.record(stream, dict(arm=arm, clean=clean, pre=pre, points=points))
        print("evaluate", label(arm), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("register", *t.STEPS))
    args = worker_args(parser)
    if args.step not in ("register", "evaluate"):
        protect(args.step == "compact")
    check(not prior.git("status", "--porcelain"), "commit the previous stage first")
    cases = t.allocate(read(t.SPEC))
    if args.step == "register":
        return register(args, cases)
    reg = stage(args.step, cases)
    output = archive(args.step)
    save(t.OUT / (args.step + ".started.json"), dict(commit=prior.git("rev-parse", "HEAD"), utc=prior.utc()))
    if args.step not in ("compact", "evaluate"):
        (t.LOCAL / args.step).mkdir()
    with prior.worker(args, t.LOCAL, cases) as (engine, tok), output.open("x") as stream:
        check(engine.runtime() == reg["protocol"]["runtime"], "runtime mismatch")
        if args.step in ("history", "addition"):
            fit_stage(args, engine, tok, cases, stream, args.step == "history")
        else:
            reader = engine.Reader(args, tok)
            with engine.torch.no_grad():
                if args.step == "compile":
                    compile_all(engine, reader, cases, stream)
                elif args.step == "evaluate":
                    evaluate(engine, reader, cases, stream)
                else:
                    write(engine, reader, cases, stream, args.step == "compact")
    save(t.OUT / (args.step + ".finished.json"), dict(utc=prior.utc(), sha256=digest(output)))


if __name__ == "__main__":
    main()
