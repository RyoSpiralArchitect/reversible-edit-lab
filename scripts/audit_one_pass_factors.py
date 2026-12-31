"""Post-readout comparisons of committed factors. No model or parameter search."""
import argparse
import csv
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import one_pass_plan as p
from diagnose_reuse import cosine
from reuse_tools import check, digest, label, read, read_lines


def diagnostics(left, right):
    """Compare the archived factor convention, without rescaling either edit."""
    check(left.shape == right.shape and left.ndim == 2 and left.shape[1] == 1, "column mismatch")
    for x in (left, right):
        check(np.isfinite(x).all() and np.any(x), "invalid column")
    ratio = np.linalg.norm(left.astype(float)) / np.linalg.norm(right.astype(float))
    return dict(equal=int(np.array_equal(left, right)), cosine=round(cosine(left, right), 9),
                norm_ratio=round(float(ratio), 9))


def fit_summary(text, expected):
    trace = [line for line in text.splitlines() if line.startswith("loss ")]
    check(0 < len(trace) <= 20, "unexpected optimizer trace")
    for line in trace:
        match = re.fullmatch(r"loss (\S+) = .+ avg prob of \[(.+)\] (\S+)", line)
        check(match and match[2] == expected, "wrong target")
        loss, probability = float(match[1]), float(match[3])
        check(np.isfinite(loss) and 0 <= probability <= 1, "invalid optimizer trace")
    return dict(logged_steps=len(trace), last_loss=loss, last_avg_prob=probability)


def arrays(path, sha):
    check(digest(path) == sha, "factor drift")
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def audit():
    """SHA checks bind the arrays. Fit logs receive their first hashes here."""
    for name, file in (("cache", p.CACHE), ("write", p.LOCK)):
        check(read(p.OUT / (name + ".finished.json"))["sha256"] == digest(file), "changed receipt")
    cases = p.verify(read(p.MANIFEST))
    factors, traces = [], []
    for arm, history, lock in zip(p.arms(cases), read_lines(p.CACHE), read_lines(p.LOCK), strict=True):
        check(list(arm) == history["arm"] == lock["arm"] and history["files"] == lock["sources"], "history")
        name, editor = arm
        index = dict(panel=p.panel(name), case=name, editor=editor)
        key = label(arm)
        locked = arrays(p.LOCAL / "locked" / (key + ".npz"), lock["factors"])
        raw = {}
        for route in ("stale", "fresh"):
            base = p.LOCAL / "factors" / (key + "." + route)
            raw[route] = arrays(Path(str(base) + ".npz"), lock["sources"][route])
            if p.panel(name) == "novel":
                log = Path(str(base) + "_C.log")
                metrics = fit_summary(log.read_text(), cases[name]["C"]["target_new"]["str"])
                traces.append(dict(**index, route=route, **metrics, log_sha256=digest(log)))
        for layer in ([5] if editor == "rome" else [4, 5, 6]):
            for role in "BC":
                for factor in "uv":
                    suffix = f"{factor}transformer.h.{layer}.mlp.c_proj.weight"
                    a = {m: locked[f"{m}/{role}/{suffix}"] for m in ("replay", "without_a", "fresh")}
                    source = {r: v[role + suffix] for r, v in raw.items()}
                    pairs = {"native_stale_vs_fresh": (source["stale"], source["fresh"]),
                             "replay_vs_without_a": (a["replay"], a["without_a"]),
                             "replay_vs_fresh": (a["replay"], a["fresh"]),
                             "without_a_vs_fresh": (a["without_a"], a["fresh"])}
                    for comparison, pair in pairs.items():
                        factors.append(dict(**index, layer=layer, role=role, factor=factor,
                                            comparison=comparison, **diagnostics(*pair)))
    return {"factors.csv": factors, "native_c.csv": traces}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    folder = parser.parse_args().out
    tables = audit()
    folder.mkdir(exist_ok=True, parents=True)
    for filename, rows in tables.items():
        with (folder / filename).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(filename, len(rows))
