"""Rebuild just the primary deltas without controls, locks, scores or held-out files.

Use a separate verifier outside the sandbox to compare this subprocess's output
to the commitments. No generation, fitting or scoring occurs in this program.
"""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd() / "scripts"))
import one_pass_plan as p
from one_pass_cache import FOLDER, load
from restore_reuse_a import LOCAL as PREP
from reuse_tools import add, bc, check, digest, label, old, prior, read, read_lines, worker_args
from run_one_pass import replay


def isolate():
    folders = [p.VAULT, p.LOCAL / "locked", p.LOCAL / "resume", old.CACHE,
               bc.LOCAL / "factors", PREP / "factors"]
    files = [p.LOCK, p.RAW, p.OUT / "prompts.json", p.OUT / "sealed.json", bc.RAW]
    if "--guarded" not in sys.argv:
        fields = [f"(subpath {json.dumps(str(f.resolve()))})" for f in folders]
        fields.extend(f"(literal {json.dumps(str(f.resolve()))})" for f in files)
        fields.append(r'(regex #"[.]fresh[.]npz$")')
        fields.append(r'(regex #"[.]log$")')
        policy = "(version 1)(allow default)(deny file-read* file-write* " + " ".join(fields) + ")"
        os.execv("/usr/bin/sandbox-exec", ["sandbox-exec", "-p", policy, sys.executable,
                                          "-I", *sys.argv, "--guarded"])
    for f in (p.VAULT / "prompts.json", p.LOCK, FOLDER / "transfer-ds1.rome.fresh.npz",
              old.CACHE / "transfer-ds1.rome.fresh.npz", bc.RAW):
        try:
            fd = os.open(f, os.O_RDONLY)
        except PermissionError:
            continue
        os.close(fd)
        raise RuntimeError("comparison inputs not sealed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = worker_args(parser)
    isolate()
    m = read(p.MANIFEST)
    cases = m["cases"]
    check(read(p.OUT / "cache.finished.json")["sha256"] == digest(p.CACHE), "input drift")
    with prior.worker(args, FOLDER, cases) as (engine, tok):
        check(engine.runtime() == m["runtime"], "runtime drift")
        reader = engine.Reader(args, tok)
        with args.out.open("x") as stream, engine.torch.no_grad():
            for arm, entry in zip(p.arms(cases), read_lines(p.CACHE), strict=True):
                key = label(arm)
                check(list(arm) == entry["arm"], "order")
                data = load(engine, FOLDER / (key + ".stale.npz"), entry["files"]["stale"], "ABC")
                request = {k: cases[arm[0]][k] for k in "BC"}
                shapes = []

                def count(_, __, kwargs):
                    shapes.append(list(kwargs["input_ids"].shape))

                h = reader.gpu.transformer.register_forward_pre_hook(count, with_kwargs=True)
                try:
                    first, last, info = replay(engine, reader, request, data["B"], data["C"], data["A"])
                finally:
                    h.remove()
                check(len(shapes) == 1, "unexpected call count")
                pre = add(engine, reader.base, first)
                result = add(engine, pre, last)
                engine.record(stream, dict(arm=arm, batch=shapes[0], pre=engine.sha(pre), state=engine.sha(result),
                                           **info))
                print("Verified", key, flush=True)


if __name__ == "__main__":
    main()
