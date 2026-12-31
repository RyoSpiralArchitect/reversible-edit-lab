"""Check the precision follow-up. --local additionally needs the private archives."""
import argparse
from collections import Counter
import csv
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_history as h
import one_pass_cache as cache
import one_pass_plan as p
import run_native_history as run
from reuse_tools import check, digest, label, read, read_lines
from reversal_design import save
from score_local_history import is_sha, validate_lock
from tabulate_local_history import is_commit


def load(path, checksum):
    check(digest(path) == checksum, "changed local archive")
    with np.load(path, allow_pickle=False) as store:
        return dict(store)


def same(left, right):
    return int(left.dtype == right.dtype and left.shape == right.shape and left.tobytes() == right.tobytes())


def verify_requests(case, split):
    """Rebuild the exact request bytes, including the preparation field whitelist."""
    for k, request in (("AB", {f: case["B"][f] for f in ("prompt", "subject")}),
                       ("BC", {f: case[f] for f in "BC"})):
        payload = (json.dumps(request, indent=2, allow_nan=False) + "\n").encode()
        check(sha256(payload).hexdigest() == split[k]["info"], "partition request mismatch")


def local_rows(arm, case, split, prep, applied, inputs, compact, lock, reference):
    key = label(arm)
    original = load(cache.FOLDER / (key + ".stale.npz"), split["source"])
    for part in ("AB", "BC"):
        path, meta = run.paths(part, arm)
        arrays = load(path, split[part]["arrays"])
        expected = {k: v for k, v in original.items() if k[0] in part}
        check(set(arrays) == set(expected) and all(same(v, expected[k]) for k, v in arrays.items()),
              "wrong split")
        request = ({k: case["B"][k] for k in ("prompt", "subject")} if part == "AB"
                   else {k: case[k] for k in "BC"})
        check(digest(meta) == split[part]["info"] and read(meta) == request, "wrong partition")
    fine = load(run.LOCAL / "vectors" / (key + ".npz"), prep["vectors"])
    coarse = load(h.LOCAL / "inputs" / (key + ".npz"), inputs["inputs"])
    routed = load(h.LOCAL / "compact" / (key + ".npz"), compact["factors"])
    full = load(h.LOCAL / "write" / (key + ".npz"), lock["factors"])
    archived = load(p.LOCAL / "locked" / (key + ".npz"), reference["factors"])
    layers = h.layers(arm[1])
    check(list(fine) == layers and set(coarse) == {k for k in original if k[0] in "BC"} |
          {"memo/" + n for n in layers}, "memo fields")
    check(all(same(coarse[k], v) for k, v in original.items() if k[0] in "BC"), "changed compact BC")
    check(sum(v.nbytes for v in fine.values()) == prep["payload"], "memo payload")
    for n in layers:
        check(sha256(fine[n].tobytes()).hexdigest() == applied["output_sha256"][n], "application column drift")
        replay_v = full["replay/B/v" + n][:, 0]
        record = dict(case=arm[0], editor=arm[1], layer=n, native=same(fine[n], replay_v),
                      cast=same(fine[n].astype(np.float32), coarse["memo/" + n]))
        for role in ("B/u", "B/v", "C/u", "C/v"):
            suffix = role + n
            target = full["replay/" + suffix]
            check(same(target, archived["replay/" + suffix]), "reference column drift")
            record[role.replace("/", "_") + "_fp32"] = same(routed["memo/" + suffix], target)
        yield record


def audit(local=False):
    stages, times = [], []
    for step in run.STEPS:
        path = run.OUT / (step + ".jsonl")
        begin, end = [read(run.OUT / f"{step}.{s}.json") for s in ("started", "finished")]
        check(is_commit(begin["commit"]) and end["sha256"] == digest(path)
              and end["runner"] == digest(Path(run.__file__)) and end["runtime"] == read(h.REG)["runtime"],
              "precision stage drift")
        times.extend([datetime.fromisoformat(r["utc"]) for r in (begin, end)])
        stages.append(read_lines(path))
    check(all(x < y for x, y in zip(times, times[1:])), "stage order")
    cases = p.verify(read(p.MANIFEST))
    history = read_lines(p.CACHE)
    inputs, compact, locks = [read_lines(h.OUT / (s + ".jsonl")) for s in ("prepare", "compact", "write")]
    summary, rows = {e: Counter() for e in p.plan.EDITORS}, []
    residual = 0.
    for arm, split, prep, app, original, fp, small, full, ref in zip(
            p.arms(cases), *stages, history, inputs, compact, locks, read_lines(p.LOCK), strict=True):
        check(all(r["arm"] == list(arm) for r in (split, prep, app, original, fp, small, full, ref)), "order")
        layers = h.layers(arm[1])
        verify_requests(cases[arm[0]], split)
        check(split["source"] == original["files"]["stale"] == fp["source"] and
              split["AB"] == prep["inputs"] and split["BC"] == app["inputs"]
              and all(is_sha(split[k][f]) for k in ("AB", "BC") for f in ("arrays", "info")), "split drift")
        check(is_sha(prep["vectors"]) and prep["vectors"] == app["vectors"] and
              prep["batch"] == list(h.SHAPE) and prep["payload"] * 5 == h.payload(arm[1])["A"]
              and prep["dtype"] == np.dtype(h.original_dtype(arm[1])).name, "precision")
        check(list(app["output_sha256"]) == layers and all(is_sha(t) for t in app["output_sha256"].values()),
              "unexpected outputs")
        residual = max(residual, validate_lock("memo", dict(app, geometry={n: {} for n in layers}), layers))
        s = summary[arm[1]]
        s.update(arms=1, layers=len(layers), native_bytes=prep["payload"],
                 fp32_bytes=fp["payload"]["memo"], original_bytes=fp["payload"]["A"], bc_bytes=fp["payload"]["BC"])
        for k in ("pre", "state"):
            actual = full["variants"]["replay"][k]
            check(actual == ref["variants"]["replay"][k], "reference drift")
            s["native_" + k] += int(actual == app[k])
            s["fp32_" + k] += int(actual == small["variants"]["memo"][k])
        if local:
            rows.extend(local_rows(arm, cases[arm[0]], split, prep, app, fp, small, full, ref))
    check(all(s["arms"] == 24 for s in summary.values()), "missing support")
    exact = all(s["native_pre"] == s["native_state"] == s["arms"] for s in summary.values())
    return dict(editors=summary, all_hashes_match=exact, max_residual=residual), rows


def export(path, local):
    stats, rows = audit(local)
    path.mkdir(parents=True)
    save(path / "precision.json", stats)
    if local:
        with (path / "columns.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--local", action="store_true")
    args = parser.parse_args()
    export(args.out, args.local)
