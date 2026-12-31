"""Development only, on the exposed #18 panel. No fresh B or fresh C fits."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reuse_tools import (add, bc, check, digest, factors, inputs, label, old, plan, prior,
                         read, read_lines, unpack, worker_args)
from reuse_measure import Panel, counts
from reuse_write import RULES, activations, rewrite
from reuse_context import CONTEXTS, context_batch
from restore_reuse_a import LOCAL, HISTORY, OUT
from reversal_design import save


def historical(engine, arm, row):
    path = LOCAL / "factors" / (label(arm) + ".npz")
    check(digest(path) == row["factors"] and list(arm) == row["arm"], "A factor drift")
    with np.load(path, allow_pickle=False) as data:
        return unpack(engine, data, "A")


def develop(engine, reader, cases, rules, destination, history):
    bank = read(bc.OUT / "prompts.json")
    check(digest(bc.OUT / "prompts.json") == read(bc.MANIFEST)["bank_sha256"], "changed bank")
    with destination.open("x") as stream, engine.torch.no_grad():
        for row in history:
            arm = tuple(row["arm"])
            case = cases[arm[0]]
            a = historical(engine, arm, row)
            b, c = factors(engine, arm)
            old.load_state(reader, reader.base)
            requests = {k: case[k] for k in "BC"}
            if all(r in RULES for r in rules):
                xs = activations(reader, engine.torch, b, requests)
                proposals = {rule: rewrite(rule, a, b, c, xs) for rule in rules}
            else:
                check(all(r in CONTEXTS for r in rules), "mixed capture types")
                proposals, _ = context_batch(reader, engine.torch, requests, a, b, c, rules)
            panel = Panel(engine, reader, case, bank)
            clean, base_lp = panel.observe(reader.base)
            seen = {}
            records = {}
            for rule, (first, last) in proposals.items():
                before = add(engine, reader.base, first)
                after = add(engine, before, last)
                state = engine.sha(before)
                if state not in seen:
                    seen[state] = panel.observe(before, base_lp)
                pre, lp = seen[state]
                post, _ = panel.observe(after, base_lp, lp)
                scores = counts(clean, pre, post, panel.targets, panel.answers)
                records[rule] = dict(pre=state, state=post["state"], scores=scores,
                                     pre_text=pre["text"], text=post["text"], first=post["first"])
            engine.record(stream, dict(arm=arm, rules=records))
            print(label(arm), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rules", nargs="+", choices=[*RULES, *CONTEXTS], default=list(RULES))
    args = worker_args(parser)
    check(read(OUT / "history.finished.json")["sha256"] == digest(HISTORY), "history receipt")
    cases, runtime, _ = inputs()
    history = read_lines(HISTORY)
    check([tuple(z["arm"]) for z in history] == [a for a in plan.arms(cases) if a[2] == "stale"], "history")
    args.out.mkdir(parents=True)
    save(args.out / "started.json", dict(utc=prior.utc(), commit=prior.git("rev-parse", "HEAD"),
                                        rules=args.rules, panel=bc.OUT.name))
    path = args.out / "development.jsonl"
    with prior.worker(args, old.CACHE, cases) as (engine, tok):
        check(engine.runtime() == runtime, "runtime drift")
        develop(engine, engine.Reader(args, tok), cases, args.rules, path, history)
    save(args.out / "finished.json", dict(utc=prior.utc(), sha256=digest(path)))


if __name__ == "__main__":
    main()
