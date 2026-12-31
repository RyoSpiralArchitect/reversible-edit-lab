"""Rehydrate #15's historical A factors for the public context diagnosis only."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_bc
from reuse_tools import ROOT, add, check, digest, inputs, label, old, pack, plan, prior, read, worker_args
from reversal_design import save

OUT = ROOT / "results/20261221_reuse_diagnosis"
LOCAL = ROOT / "work" / OUT.name
HISTORY = OUT / "history.jsonl"


def main():
    args = worker_args(argparse.ArgumentParser(description=__doc__))
    cases, runtime, _ = inputs()
    local = LOCAL / "factors"
    local.mkdir(parents=True)
    save(OUT / "history.started.json", dict(utc=prior.utc(), commit=prior.git("rev-parse", "HEAD"),
                                            runtime=runtime))
    with prior.worker(args, old.CACHE, cases) as (engine, tok), patch.object(run_bc, "LOCAL", LOCAL):
        check(engine.runtime() == runtime, "runtime drift")
        fit = run_bc.c_editor(args, engine, tok)
        clean = engine.load_model(args).state_dict()
        base = {n: clean[n] for n in engine.NAMES}
        with HISTORY.open("x") as stream:
            for name in cases:
                for editor in plan.EDITORS:
                    arm = (name, editor, "stale")
                    meta = read(old.CACHE / (label(arm) + ".json"))
                    pairs = fit(arm, cases[name]["A"], base)
                    after = engine.sha({**clean, **add(engine, base, pairs)})
                    check(after == meta["after_a"] == meta["undo_b"], "historical A differs")
                    path = local / (label(arm) + ".npz")
                    with path.open("xb") as f:
                        np.savez(f, **pack(pairs, "A"))
                    engine.record(stream, dict(arm=arm, after_a=after, factors=digest(path)))
                    print(label(arm), after, flush=True)
    save(OUT / "history.finished.json", dict(utc=prior.utc(), sha256=digest(HISTORY)))


if __name__ == "__main__":
    main()
