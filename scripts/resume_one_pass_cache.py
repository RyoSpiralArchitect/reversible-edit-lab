"""One-use recovery of the interrupted cache stage, prior to any novel fit.

Run from repository root only if the original 14-row interruption exists.
Full replays should just run the registered uninterrupted cache stage.
"""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd() / "scripts"))
import one_pass_cache as cache
import one_pass_plan as p
from reuse_tools import check, digest, label, old, prior, read, read_lines, worker_args
from reversal_design import save


def main():
    args = worker_args(argparse.ArgumentParser(description=__doc__))
    prior.isolate(p.VAULT)
    cases = p.verify(read(p.MANIFEST))
    commit = prior.original(p.MANIFEST)
    check(prior.git("rev-parse", "HEAD") == commit == read(p.OUT / "cache.started.json")["commit"]
          and prior.git("rev-parse", commit + "^") == read(p.MANIFEST)["commit"]
          and not prior.git("status", "--porcelain", "--untracked-files=no"), "changed source")
    schedule = p.arms(cases)
    prefix = read_lines(p.CACHE)
    check([tuple(z["arm"]) for z in prefix] == schedule[:14] and all(not z["fits"] for z in prefix)
          and p.CACHE.read_bytes().endswith(b"\n"), "not the recorded interruption")
    expected = {label(z["arm"]) + "." + k + ".npz": h for z in prefix for k, h in z["files"].items()}
    check({f.name: digest(f) for f in cache.FOLDER.iterdir()} == expected and len(expected) == 28,
          "partial fit or changed data")
    scratch = p.LOCAL / "resume"
    scratch.mkdir()
    suffix = scratch / "suffix.jsonl"
    initial = digest(p.CACHE)
    save(p.OUT / "cache.interrupted.json", dict(utc=prior.utc(), reason="app update during history reconstruction",
         completed=14, files=28, fits=0, prefix_sha256=initial, next_arm=schedule[14],
         recovery_sha256=digest(Path(__file__)), commit=commit))
    with prior.worker(args, scratch / "factors", cases) as (engine, tok):
        check(engine.runtime() == old.inputs()[1], "runtime drift")
        with patch.object(p, "LOCAL", scratch), patch.object(cache, "FOLDER", scratch / "factors"), \
                patch.object(p, "CACHE", suffix), patch.object(p, "arms", lambda _: schedule[14:]):
            cache.cache(args, engine, tok, cases)
    check(digest(p.CACHE) == initial and [tuple(r["arm"]) for r in read_lines(suffix)] == schedule[14:],
          "unexpected schedule")
    for f in (scratch / "factors").iterdir():
        dest = cache.FOLDER / f.name
        check(not dest.exists(), "would overwrite factor")
        f.rename(dest)
    with p.CACHE.open("ab") as out:
        out.write(suffix.read_bytes())
    check(read_lines(p.CACHE) == prefix + read_lines(suffix), "history splice")
    save(p.OUT / "cache.finished.json", dict(utc=prior.utc(), sha256=digest(p.CACHE),
                                             completed_after_resume=34, suffix_sha256=digest(suffix)))


if __name__ == "__main__":
    main()
