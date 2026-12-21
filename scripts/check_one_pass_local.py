"""Independent CPU reconstruction of replay commitments and exact token decoding."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import one_pass_plan as p
from reuse_tools import check, digest, label, prior, read, read_lines
from reversal_design import REF


def states(engine, args, cases):
    torch = engine.torch
    model = engine.load_model(args)
    base = {n: model.get_parameter(n).detach() for n in engine.NAMES}

    def apply(before, file, tag, role):
        result = {n: w.clone() for n, w in before.items()}
        names = [n for n in engine.NAMES if tag + "u" + n in file]
        check(names == ([engine.NAMES[1]] if role == "rome" else engine.NAMES), "layer mismatch")
        for n in names:
            u, v = file[tag + "u" + n], file[tag + "v" + n]
            check(u.shape == (3072, 1) and v.shape == (768, 1), "rank mismatch")
            result[n] += (torch.from_numpy(u) @ torch.from_numpy(v).T).float()
        return result

    check(read(p.OUT / "write.finished.json")["sha256"] == digest(p.LOCK)
          and read(p.OUT / "cache.finished.json")["sha256"] == digest(p.CACHE), "missing receipts")
    counts = dict(sources=0, writes=0, unique_final=set(), fits=0)
    for arm, cache, lock in zip(p.arms(cases), read_lines(p.CACHE), read_lines(p.LOCK), strict=True):
        check(cache["arm"] == lock["arm"] == list(arm) and lock["sources"] == cache["files"], "schedule")
        key = label(arm)
        for route in ("stale", "fresh"):
            path = p.LOCAL / "factors" / (key + "." + route + ".npz")
            check(digest(path) == cache["files"][route], "factor drift")
            with np.load(path, allow_pickle=False) as file:
                pre = apply(base, file, "B", arm[1])
                post = apply(pre, file, "C", arm[1])
                info = cache["states"][route]
                check(engine.sha(pre) == info["pre"] and engine.sha(post) == info["native"], "cache mismatch")
                counts["sources"] += 2
        if arm[0].startswith("novel-"):
            for fit in ("A", "AB", "B", "stale_C", "fresh_C"):
                path = p.LOCAL / "factors" / (key + "." + fit + ".log")
                check(path.stat().st_size > 0, "missing fit log")
                counts["fits"] += 1
        path = p.LOCAL / "locked" / (key + ".npz")
        check(digest(path) == lock["factors"], "write factor drift")
        with np.load(path, allow_pickle=False) as file:
            for m in p.methods(arm[0]):
                row = lock["variants"][m]
                before = apply(base, file, m + "/B/", arm[1])
                after = apply(before, file, m + "/C/", arm[1])
                check(engine.sha(before) == row["pre"] and engine.sha(after) == row["state"],
                      "unregistered state " + key + "/" + m)
                counts["writes"] += 2
                counts["unique_final"].add(row["state"])
    counts["unique_final"] = len(counts["unique_final"])
    print("Verified", counts)


def decode(tok, raw):
    decoded = {}
    count = 0
    for row in read_lines(raw):
        if "clean" in row:
            points = [row["clean"], *row["pre"].values(), *row["points"].values()]
        else:
            points = [v for level in row["points"].values() for v in level.values()]
        for z in points:
            outputs = {**z["text"], **z.get("controls", {})}
            check(set(outputs) == set(z["ids"]), "missing continuations")
            for k, text in outputs.items():
                ids = tuple(z["ids"][k])
                if ids not in decoded:
                    decoded[ids] = tok.decode(list(ids))
                check(decoded[ids] == text, "wrong decoded text")
                count += 1
    print(raw.parent.name, count, "continuations verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", dest="model_dir", type=Path, required=True)
    parser.add_argument("--before-evaluation", action="store_true")
    parser.add_argument("--guarded", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.before_evaluation:
        prior.isolate(p.VAULT)
    import run_reversal as engine
    engine.torch.set_num_threads(1)
    for filename, h in REF["model_files"].items():
        check(engine.chain.digest_file(args.model_dir / filename) == h, "model pin")
    cases = p.verify(read(p.MANIFEST))
    states(engine, args, cases)
    if not args.before_evaluation:
        from diagnose_reuse import RAW
        tok = engine.AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
        for path in (RAW, p.RAW):
            decode(tok, path)


if __name__ == "__main__":
    main()
