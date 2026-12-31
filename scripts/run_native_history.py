"""Check source precision with separate B-only and application input partitions."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_history as h
import one_pass_cache as cache
import one_pass_plan as p
from restore_reuse_a import LOCAL as PREP
from reuse_tools import add, bc, check, digest, label, old, prior, read, read_lines, worker_args
from reuse_write import response
from reversal_design import encode, save
from run_one_pass import replay

OUT = p.ROOT / "results/20270101_history_precision"
LOCAL = p.ROOT / "work" / OUT.name
STEPS = ("split", "prepare", "apply")


def restrict(stage):
    other = "BC" if stage == "prepare" else "AB"
    folders = [LOCAL / other, p.LOCAL, p.OUT, h.LOCAL, h.OUT, PREP / "factors",
               old.CACHE, old.WORK, bc.LOCAL, bc.previous.LOCAL]
    if "--guarded" not in sys.argv:
        fields = [f"(subpath {json.dumps(str(f.resolve()))})" for f in folders]
        policy = "(version 1)(allow default)(deny file-read* file-write* " + " ".join(fields) + ")"
        os.execv("/usr/bin/sandbox-exec", ["sandbox-exec", "-p", policy, sys.executable,
                                          "-I", *sys.argv, "--guarded"])
    for f in (LOCAL / other / "transfer-ds1.rome.npz", p.LOCK, h.OUT / "write.jsonl",
              cache.FOLDER / "transfer-ds1.rome.stale.npz"):
        try:
            with f.open("rb"):
                raise RuntimeError("separation failed")
        except PermissionError:
            continue


def paths(partition, arm):
    root = LOCAL / partition
    return root / (label(arm) + ".npz"), root / (label(arm) + ".json")


def split(stream):
    cases = p.verify(read(p.MANIFEST))
    for role in ("AB", "BC"):
        (LOCAL / role).mkdir(parents=True)
    for arm, original in zip(p.arms(cases), read_lines(p.CACHE), strict=True):
        check(original["arm"] == list(arm), "source order")
        engine = SimpleNamespace(NAMES=h.layers(arm[1]))
        source = original["files"]["stale"]
        data = cache.load(engine, cache.FOLDER / (label(arm) + ".stale.npz"), source, "ABC")
        case = cases[arm[0]]
        row = dict(arm=arm, source=source)
        for part in ("AB", "BC"):
            arrays, info = paths(part, arm)
            request = ({k: case["B"][k] for k in ("prompt", "subject")} if part == "AB"
                       else {k: case[k] for k in "BC"})
            save(info, request)
            checksum = cache.archive(engine, arrays, {k: data[k] for k in part})
            row[part] = dict(arrays=checksum, info=digest(info))
        stream.write(encode(row) + "\n")


def compile_native(engine, reader, request, a, b):
    """Observe the two summands in the unchanged FP32 preparation pass."""
    check(set(request) == {"prompt", "subject"}, "unexpected preparation fields")
    terms = []

    def observe(pair, x):
        value = response(pair, x)
        terms.append(value)
        return value

    with patch.object(h, "response", observe):
        rounded = h.compile_b(engine, reader, request["prompt"], request["subject"], a, b)
    check(len(terms) == 2 * len(b), "missing response")
    native = {}
    for i, n in enumerate(b):
        v = (terms[2*i] + terms[2*i+1]).astype(b[n][1].dtype)
        check(np.array_equal(v.astype(np.float32), rounded[n]), "cast mismatch")
        native[n] = v
    return native


def apply_native(engine, reader, requests, b, c, memo):
    check(set(requests) == {"B", "C"} and list(b) == list(c) == list(memo), "invalid inputs")
    names = iter(b)
    seen = []

    def targets(_, pb, pc, x, y):
        n = next(names)
        v = memo[n]
        check(pb is b[n] and pc is c[n] and v.dtype == pb[1].dtype and v.shape == (768,)
              and np.isfinite(v).all(), "wrong layer or precision")
        seen.append(n)
        return v, response(pb, y) + response(pc, y)

    with patch.object(h.ctx, "targets", targets):
        first, last, info = replay(engine, reader, requests, b, c)
    check(seen == list(memo), "missing layer")
    pre = add(engine, reader.base, first)
    final = add(engine, pre, last)
    return dict(pre=engine.sha(pre), state=engine.sha(final), **info,
                output_sha256={n: sha256(v.tobytes()).hexdigest() for n, (_, v) in first.items()})


def worker(args, stream):
    preparing = args.step == "prepare"
    part = "AB" if preparing else "BC"
    archive = LOCAL / "vectors"
    if preparing:
        archive.mkdir()
    entries = read_lines(OUT / "split.jsonl")
    check(len(entries) == 48 and len({tuple(r["arm"]) for r in entries}) == 48, "arm count")
    vectors = [None] * 48 if preparing else read_lines(OUT / "prepare.jsonl")
    with prior.worker(args, LOCAL / part, {}) as (engine, tok), engine.torch.no_grad():
        check(engine.runtime() == read(OUT / "split.finished.json")["runtime"], "runtime drift")
        reader = engine.Reader(args, tok)
        for entry, receipt in zip(entries, vectors, strict=True):
            arm = entry["arm"]
            path = archive / (label(arm) + ".npz")
            arrays, info = paths(part, arm)
            check(digest(info) == entry[part]["info"], "request drift")
            factors = cache.load(engine, arrays, entry[part]["arrays"], part)
            check(list(factors["B"]) == h.layers(arm[1]), "wrong input layers")
            if preparing:
                native = compile_native(engine, reader, read(info), factors["A"], factors["B"])
                with path.open("xb") as f:
                    np.savez(f, **native)
                result = dict(payload=sum(v.nbytes for v in native.values()), batch=h.SHAPE,
                              dtype=str(next(iter(native.values())).dtype))
            else:
                check(arm == receipt["arm"] and digest(path) == receipt["vectors"], "changed vectors")
                with np.load(path, allow_pickle=False) as data:
                    native = dict(data)
                result = apply_native(engine, reader, read(info), factors["B"], factors["C"], native)
            engine.record(stream, dict(arm=arm, inputs=entry[part], vectors=digest(path), **result))
            print(args.step, label(arm), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=STEPS)
    args = worker_args(parser)
    if not args.guarded:
        check(not prior.git("status", "--porcelain"), "commit before each step")
    if args.step != "split":
        restrict(args.step)
    commit = prior.git("rev-parse", "HEAD")
    for step in STEPS[:STEPS.index(args.step)]:
        path = OUT / (step + ".jsonl")
        end = read(OUT / (step + ".finished.json"))
        check(end["sha256"] == digest(path) and end["runner"] == digest(Path(__file__)), "changed stage")
        if STEPS.index(step) == STEPS.index(args.step) - 1:
            check(prior.original(path) == commit, "wrong parent")
    save(OUT / (args.step + ".started.json"), dict(commit=commit, utc=prior.utc()))
    path = OUT / (args.step + ".jsonl")
    with path.open("x") as stream:
        if args.step == "split":
            split(stream)
        else:
            worker(args, stream)
    runtime = read(h.REG)["runtime"] if args.step == "split" else read(OUT / "split.finished.json")["runtime"]
    save(OUT / (args.step + ".finished.json"), dict(utc=prior.utc(), sha256=digest(path),
                                                   runner=digest(Path(__file__)), runtime=runtime))


if __name__ == "__main__":
    main()
