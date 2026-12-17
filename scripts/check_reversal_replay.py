"""Optional local receipt verification with GPT-2 and the CPU optimizer cache.

No inference, new fits, policy decisions or KL estimation. Only inputs, state
hashes, and the correspondence of saved target text to token IDs are checked.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_reversal as run
from reversal_design import BANKS, OUT, REF, arms, check, gain, label, read_lines


def decode(tok, row):
    for p in (row["before"], *row["points"]):
        check({k: tok.decode(p["ids"][k]) for k in row["targets"]} == p["text"], "text/token mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--text-only", action="store_true")
    args = parser.parse_args()
    run.torch.set_num_threads(1)
    for name, h in REF["model_files"].items():
        check(run.chain.digest_file(args.model_dir / name) == h, "model pin " + name)
    tok = run.AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    names = ["development"] if args.development_only else ["development", *BANKS]
    for name in names:
        rows = read_lines(OUT / (name + ".jsonl"))
        for r in rows:
            decode(tok, r)
        print(name, sum(1 + len(r["points"]) for r in rows), "pre/post text panels verified", flush=True)
    if args.text_only:
        return
    model = run.load_model(args)
    base = {n: model.get_parameter(n).detach().clone() for n in run.NAMES}
    rows = read_lines(OUT / "development.jsonl")
    check([tuple(r["arm"]) for r in rows] == list(arms()), "incomplete development")
    model_state = model.state_dict()
    for r in rows:
        arm = tuple(r["arm"])
        info, before, compose = run.rebuild(arm, base)
        check(run.sha(before) == r["pre"], "pre-C")
        check(run.sha({**model_state, **before}) == info["pre_full"], "pre-C full state")
        check(run.sha({**model_state, **compose(1, 0)}) == info["native_full"], "post-C full state")
        for p in r["points"]:
            check(run.sha(compose(*gain(p))) == p["state"], "state mismatch " + label(arm))
    print(len(rows), "pairs of full state hashes and", sum(len(r["points"]) for r in rows), "dose hashes verified")


if __name__ == "__main__":
    main()
