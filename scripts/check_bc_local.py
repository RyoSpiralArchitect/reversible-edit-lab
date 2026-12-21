"""Reassemble local FP32 states directly and optionally decode every saved token list."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bc_plan as p
from reversal_design import REF, check, digest, label, read, read_lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", dest="model_dir", type=Path, required=True)
    parser.add_argument("--before-evaluation", action="store_true")
    parser.add_argument("--guarded", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.before_evaluation:
        p.prior.isolate(p.VAULT)
    import run_reversal as engine
    torch = engine.torch
    torch.set_num_threads(1)
    for name, h in REF["model_files"].items():
        check(engine.chain.digest_file(args.model_dir / name) == h, "model pin " + name)
    model = engine.load_model(args)
    base = {n: model.get_parameter(n).detach() for n in engine.NAMES}
    locks = read_lines(p.LOCK)
    check(read(p.OUT / "write.finished.json")["sha256"] == digest(p.LOCK), "lock receipt")
    check([tuple(z["arm"]) for z in locks] == p.plan.arms(p.old.inputs()[0]), "schedule")
    count = 0

    def apply(before, u, v, expected):
        nonlocal count
        state = {n: value.clone() for n, value in before.items()}
        for name in u:
            delta = torch.from_numpy(u[name]) @ torch.from_numpy(v[name]).T
            state[name] += delta.float()
        check(engine.sha(state) == expected, "reassembled state mismatch")
        count += 1
        return state

    for r in locks:
        key = label(r["arm"])
        path = p.LOCAL / "factors" / (key + ".npz")
        check(digest(path) == r["factors"], "factor receipt")
        with np.load(path, allow_pickle=False) as f, np.load(p.old.CACHE / (key + ".npz"),
                                                           allow_pickle=False) as old:
            names = [n for n in engine.NAMES if "Bright" + n in old]
            bv = {n: old["Bleft" + n] for n in names}
            for bit in "01":
                bu = {n: f["B1u" + n] if bit == "1" else old["Bright" + n] for n in names}
                check(all(np.array_equal(f["B1v" + n], bv[n]) for n in names), "B output drift")
                state = apply(base, bu, bv, r["pre"][bit])
                raw = "raw" + bit
                cv = {n: f[raw + "v" + n] for n in names}
                if bit == "0":
                    check(all(np.array_equal(cv[n], old["Cleft" + n]) and
                              np.array_equal(f[raw + "u" + n], old["Cright" + n]) for n in names),
                          "original C factor drift")
                apply(state, {n: f[raw + "u" + n] for n in names}, cv, r["native"][bit])
                for flag in "01":
                    cell = bit + flag
                    check(all(np.array_equal(cv[n], f[cell + "v" + n]) for n in names), "C output drift")
                    apply(state, {n: f[cell + "u" + n] for n in names}, cv, r["states"][cell])
    print(count, "state hashes verified")
    if args.before_evaluation:
        return
    tok = engine.AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    decoded = {}
    count = 0
    for r, lock in zip(read_lines(p.RAW), locks, strict=True):
        check(r["arm"] == lock["arm"], "wrong arm")
        for z in (r["clean"], *r["pre"].values(), *r["points"].values()):
            check(set(z["ids"]) == set(z["text"]) | set(z["controls"]), "coverage")
            for k, text in {**z["text"], **z["controls"]}.items():
                ids = tuple(z["ids"][k])
                if ids not in decoded:
                    decoded[ids] = tok.decode(list(ids))
                check(decoded[ids] == text, "token/text mismatch")
                count += 1
    print(count, "continuations verified")


if __name__ == "__main__":
    main()
