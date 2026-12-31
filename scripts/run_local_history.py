"""Stage the exposed history diagnostic. No factor fitting or candidate search."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_history as h
import one_pass_cache as cache
import one_pass_plan as p
from reuse_measure import Panel
from reuse_tools import add, check, digest, label, pack, prior, read, read_lines, unpack, worker_args
from reversal_design import save


def block_originals():
    """The compact writer gets the memo and B/C, with #19's private archive unreadable."""
    if "--guarded" not in sys.argv:
        policy = ("(version 1)(allow default)(deny file-read* file-write* (subpath " +
                  json.dumps(str(p.LOCAL.resolve())) + "))")
        os.execv("/usr/bin/sandbox-exec", ["sandbox-exec", "-p", policy, sys.executable,
                                          "-I", *sys.argv, "--guarded"])
    sample = read_lines(p.CACHE)[0]
    try:
        with source_path(sample["arm"]).open("rb"):
            raise RuntimeError("original factors still readable")
    except PermissionError:
        pass


def source_path(arm):
    return cache.FOLDER / (label(arm) + ".stale.npz")


def records(stage):
    return read_lines(h.OUT / (stage + ".jsonl"))


def require_parent(step, cases):
    reg = read(h.REG)
    check(reg["protocol"] == h.protocol(cases), "changed design")
    parent = prior.original(h.REG)
    check(prior.git("rev-parse", parent + "^") == reg["commit"], "registration ancestry")
    for previous in h.STAGES:
        if step == previous:
            break
        path = h.OUT / (previous + ".jsonl")
        start, end = [h.OUT / f"{previous}.{s}.json" for s in ("started", "finished")]
        commit = prior.original(path)
        check(prior.git("rev-parse", commit + "^") == parent == read(start)["commit"]
              and prior.original(start) == prior.original(end) == commit and read(end)["sha256"] == digest(path),
              "broken predecessor")
        check([r["arm"] for r in records(previous)] == reg["protocol"]["order"], "arm order")
        parent = commit
    check(prior.git("rev-parse", "HEAD") == parent, "stage ancestry")
    return reg["runtime"]


def prepare(engine, reader, cases, stream, resume=False):
    destination = h.LOCAL / "inputs"
    schedule = list(zip(p.arms(cases), read_lines(p.CACHE), strict=True))
    if resume:
        prefix = h.OUT / "initial" / "prepare.jsonl"
        interrupted = read(h.OUT / "initial" / "interruption.json")
        first, = read_lines(prefix)
        arm, row = schedule.pop(0)
        check(digest(prefix) == interrupted["prefix_sha256"] and first["arm"] == list(arm)
              and first["payload"] == h.payload(arm[1]) and first["source"] == row["files"]["stale"]
              and interrupted["next_arm"] == list(schedule[0][0])
              and {f.name: digest(f) for f in destination.iterdir()} == interrupted["prepared_files"]
              == {label(arm) + ".npz": first["inputs"]}, "interrupted prefix drift")
        stream.write(prefix.read_text())
        stream.flush()
    else:
        destination.mkdir(parents=True)
    for arm, row in schedule:
        source = source_path(arm)
        check(row["arm"] == list(arm) and digest(source) == row["files"]["stale"], "history mismatch")
        with np.load(source, allow_pickle=False) as data:
            a, b = [unpack(engine, data, role) for role in "AB"]
            question = cases[arm[0]]["B"]
            check(list(b) == h.layers(arm[1]), "unexpected layers")
            memo = h.compile_b(engine, reader, question["prompt"], question["subject"], a, b)
            c = unpack(engine, data, "C")
        arrays = {**pack(b, "B"), **pack(c, "C"), **{"memo/" + n: v for n, v in memo.items()}}
        check(all(v.dtype == np.float32 for v in memo.values()) and
              all(x.dtype == h.original_dtype(arm[1]) for tag, pairs in (("A", a), ("B", b), ("C", c))
                  for x in pack(pairs, tag).values()), "precision")
        path = destination / (label(arm) + ".npz")
        with path.open("xb") as f:
            np.savez(f, **arrays)
        sizes = dict(A=sum(x.nbytes for x in pack(a, "A").values()), memo=sum(v.nbytes for v in memo.values()),
                     BC=sum(v.nbytes for tag, pairs in (("B", b), ("C", c)) for v in pack(pairs, tag).values()))
        check(sizes == h.payload(arm[1]), "payload")
        engine.record(stream, dict(arm=arm, source=row["files"]["stale"], inputs=digest(path),
                                   payload=sizes, batch=h.SHAPE))
        print("prepare", label(arm), flush=True)


def memo_inputs(engine, arm, entry):
    path = h.LOCAL / "inputs" / (label(arm) + ".npz")
    check(entry["arm"] == list(arm) and digest(path) == entry["inputs"], "changed memo inputs")
    with np.load(path, allow_pickle=False) as data:
        b, c = [unpack(engine, data, role) for role in "BC"]
        memo = {n: data["memo/" + n] for n in b}
        check(list(b) == list(c) == h.layers(arm[1]) and len(data.files) == 5 * len(b)
              and len(set(data.files)) == len(data.files), "unexpected compact input")
    return b, c, memo


def write(engine, reader, cases, stream, compact):
    stage = "compact" if compact else "write"
    destination = h.LOCAL / stage
    destination.mkdir()
    inputs = {tuple(r["arm"]): r for r in records("prepare")}
    siblings = h.donors(cases)
    for arm in p.arms(cases):
        name, editor = arm
        entry = inputs[arm]
        request = {k: cases[name][k] for k in "BC"}
        if compact:
            b, c, memo = memo_inputs(engine, arm, entry)
            kwargs = dict(memo=memo)
            sources = dict(memo_file=entry["inputs"])
        else:
            mate = (siblings[name], editor)
            sources = dict(recipient=entry["source"], sibling=inputs[mate]["source"])
            original = cache.load(engine, source_path(arm), sources["recipient"], "ABC")
            donor = cache.load(engine, source_path(mate), sources["sibling"], "ABC")
            b, c = original["B"], original["C"]
            kwargs = dict(a=original["A"], other=donor["A"])
        variants, pairs = {}, {}
        for m in (("memo",) if compact else h.METHODS):
            first, last, info = h.write_one(engine, reader, request, m, b, c, **kwargs)
            pre = add(engine, reader.base, first)
            after = add(engine, pre, last)
            variants[m] = dict(pre=engine.sha(pre), state=engine.sha(after), **info)
            pairs[m + "/B/"] = first
            pairs[m + "/C/"] = last
        checksum = cache.archive(engine, destination / (label(arm) + ".npz"), pairs)
        engine.record(stream, dict(arm=arm, sources=sources, factors=checksum, variants=variants))
        print(stage, label(arm), flush=True)


def evaluate(engine, reader, cases, stream):
    from score_one_pass import receipts
    ref_cases, bank, _ = receipts()
    check(cases == ref_cases, "changed case list")
    for arm, full, compact in zip(p.arms(cases), records("write"), records("compact"), strict=True):
        panel = Panel(engine, reader, cases[arm[0]], bank)
        clean, base_lp = panel.observe(reader.base)
        pre, points = {}, {}
        for stage, record, methods in (("write", full, h.METHODS), ("compact", compact, ("memo",))):
            check(record["arm"] == list(arm) and tuple(record["variants"]) == methods, "missing lock")
            tags = [m + "/" + k + "/" for m in methods for k in "BC"]
            pairs = cache.load(engine, h.LOCAL / stage / (label(arm) + ".npz"), record["factors"], tags)
            for m, lock in record["variants"].items():
                before = add(engine, reader.base, pairs[m + "/B/"])
                after = add(engine, before, pairs[m + "/C/"])
                check(engine.sha(before) == lock["pre"] and engine.sha(after) == lock["state"], "weight drift")
                pre[m], lp = panel.observe(before, base_lp)
                points[m], _ = panel.observe(after, base_lp, lp)
        prior.verify_text(dict(before=clean, points=[*pre.values(), *points.values()], targets=panel.targets),
                          reader.tok)
        engine.record(stream, dict(arm=arm, clean=clean, pre=pre, points=points))
        print("evaluate", label(arm), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("register", *h.STAGES))
    parser.add_argument("--resume-first", action="store_true", help="only for the recorded initial interruption")
    args = worker_args(parser)
    check(not args.resume_first or args.step == "prepare", "unexpected resume")
    if args.step == "compact":
        block_originals()
    check(not prior.git("status", "--porcelain"), "commit the previous stage first")
    cases = p.verify(read(p.MANIFEST))
    head = prior.git("rev-parse", "HEAD")
    if args.step == "register":
        with prior.worker(args, h.LOCAL, cases) as (engine, tok):
            return save(h.REG, dict(utc=prior.utc(), commit=head, protocol=h.protocol(cases),
                                    runtime=engine.runtime()))
    runtime = require_parent(args.step, cases)
    path = h.OUT / (args.step + ".jsonl")
    save(h.OUT / (args.step + ".started.json"), dict(utc=prior.utc(), commit=head, resume_first=args.resume_first))
    with prior.worker(args, h.LOCAL, cases) as (engine, tok), engine.torch.no_grad():
        check(runtime == engine.runtime(), "runtime drift")
        reader = engine.Reader(args, tok)
        with path.open("x") as stream:
            if args.step == "prepare":
                prepare(engine, reader, cases, stream, args.resume_first)
            elif args.step == "evaluate":
                evaluate(engine, reader, cases, stream)
            else:
                write(engine, reader, cases, stream, args.step == "compact")
    save(h.OUT / (args.step + ".finished.json"), dict(utc=prior.utc(), sha256=digest(path)))


if __name__ == "__main__":
    main()
