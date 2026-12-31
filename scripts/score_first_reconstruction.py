"""Score fixed first-layer estimates, or audit their archived comparisons without a model."""
import argparse
import csv
from datetime import datetime
from hashlib import sha256
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reconstruct_first as f
from audit_first_reconstruction import compare
from audit_native_history import load, same
from reuse_tools import check, digest, label, prior, read, read_lines
from reversal_design import REF, save
from score_local_history import is_sha
from tabulate_local_history import is_commit

RESULT = f.OUT / "comparison.json"
GROUPS = ("twins", "conflicting_targets", "different_subjects", "different_relations")
ED = ("rome", "memit")
ELTS = 3072 * 768


def twin_digests():
    with (f.t.OUT / "analysis/first_layer.csv").open() as stream:
        return {(row["case"+k], row["editor"]): (row["Au"+k], row["Av"+k], row["Bu"+k])
                for row in csv.DictReader(stream) for k in ("1", "2")}


def receipts():
    start, end = read(f.MARKER), read(f.DONE)
    manifest = f.request_table()
    check(read(f.REQUESTS) == manifest and start["requests"] == digest(f.REQUESTS)
          and is_commit(start["commit"]) and start["blocked"] == len(f.restricted())
          and datetime.fromisoformat(start["utc"]) < datetime.fromisoformat(end["utc"])
          and end["captures"] == 32 and end["sha256"] == digest(f.PREDICTIONS), "receipt drift")
    sets = [(f.t.OUT / "history.jsonl", f.t.OUT), (f.native.OUT / "split.jsonl", f.h.OUT)]
    originals, writes = [], []
    for source, folder in sets:
        originals += read_lines(source)
        writes += read_lines(folder / "write.jsonl")
    cases = read(f.p.MANIFEST)["cases"]
    estimates = read_lines(f.PREDICTIONS)
    activations = {}
    for request, est, orig, writer in zip(manifest["order"], estimates, originals, writes, strict=True):
        arm = request["arm"]
        check(arm == est["arm"] == orig["arm"] == writer["arm"], "order")
        check(all(is_sha(est[k]) for k in ("estimate", "x", "u", "v"))
              and math.isfinite(est["gain"]) and abs(est["gain"]) > 1e-10, "prediction fields")
        twin = request["twin"]
        n = request["layer"]
        question = request["question"]
        key = (n, question["subject"], question["prompt"])
        check(activations.setdefault(key, est["x"]) == est["x"], "different input for shared prompt")
        if twin:
            check(orig["factors"] == writer["recipient"] and request["bc"] == writer["inputs"], "twin sources")
        else:
            check(orig["source"] == writer["sources"]["recipient"] and request["bc"] == orig["BC"]["arrays"],
                  "previous sources")
        group = "twins" if twin else cases[arm[0]]["pair"]
        check(all(is_sha(v) for v in (request["memo"], request["bc"], request["response"], writer["factors"])),
              "archive references")
        header = dict(arm=arm, group=group, layer=n, estimate=est["estimate"], control=writer["factors"],
                      original=orig["factors"] if twin else orig["AB"]["arrays"])
        yield request, est, header
    check(len(activations) == 64, "activation coverage")


def examples(model, locked):
    """No new forward passes. Check the private inputs and recompute each comparison."""
    from safetensors import safe_open
    path = model / "model.safetensors"
    check(digest(path) == REF["model_files"][path.name], "model pin")
    with safe_open(path, framework="numpy") as archive:
        base = {n: archive.get_tensor(n.removeprefix("transformer.")) for n in f.LAYERS}
    for request, est, header in locked:
        n, twin = request["layer"], request["twin"]
        name = label(request["arm"]) + ".npz"
        pred = load(f.LOCAL / name, est["estimate"])
        x, vhat = pred["x"], pred["estimate"]
        u, v, r = f.retained(request)
        check(x.shape == (3072,) and float(x @ u) == est["gain"]
              and all(sha256(a.tobytes()).hexdigest() == est[k]
                      for a, k in ((x, "x"), (u, "u"), (vhat, "v"))), "wrong estimate")
        directory = f.t.LOCAL / "history" if twin else f.native.LOCAL / "AB"
        truth = load(directory / name, header["original"])
        check(same(u, truth["Bu"+n][:, 0]) and same(v, truth["Bv"+n][:, 0]), "retained B changed")
        written = load((f.t.LOCAL if twin else f.h.LOCAL) / "write" / name, header["control"])
        b = written["without_a/B/v"+n][:, 0]
        check(same(b, (est["gain"] * v.astype(float)).astype(v.dtype)), "without_a differs")
        a = (truth["Au"+n][:, 0], truth["Av"+n][:, 0])
        yield header, (x, a, (u, v), r, vhat, base[n])


def measure(model, locked):
    for header, inputs in examples(model, locked):
        yield {**header, **compare(*inputs)}


def verify(rows, locked):
    columns = twin_digests()
    for row, (_, est, header) in zip(rows, locked, strict=True):
        check(all(row[k] == v for k, v in header.items()), "comparison pairing")
        if row["group"] == "twins":
            check(columns[tuple(row["arm"])] == (row["au"], row["av"], est["u"]), "factor contrast drift")
        for col in ("u", "v"):
            check(is_sha(row["a"+col]) and type(row["same_"+col]) == int and
                  row["same_"+col] == int(est[col] == row["a"+col]), "column digest")
        local, matrix, lower, mx = [row[k] for k in ("local_error", "matrix_error", "lower_bound", "max_abs")]
        check(all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in (local, matrix, lower, mx))
              and lower <= 1 + 1e-12 and matrix + 1e-12 >= lower, "invalid error or bound")
        if row["same_u"]:
            check(lower == 0. and (not row["same_v"] or matrix == 0.), "identical input")
        n = row["unequal"]
        check(type(n) == int and 0 <= n <= ELTS and (n == 0) == (mx == 0.)
              and type(row["same_state"]) == int and row["same_state"] in (0, 1) and (not row["same_state"] or n == 0)
              and (matrix > 0 or n == 0), "invalid rounded counts")
    blocks = []
    for name in GROUPS:
        for ed in ED:
            block = [r for r in rows if r["group"] == name and r["arm"][1] == ed]
            check(len(block) == (16 if name == "twins" else 8), "missing subgroup")
            errors = [r["matrix_error"] for r in block]
            blocks.append(dict(group=name, editor=ed, n=len(block),
                               **{k: sum(r[k] for r in block) for k in ("same_u", "same_v", "same_state", "unequal")},
                               elements=ELTS * len(block), max_abs=max(r["max_abs"] for r in block),
                               max_local=max(r["local_error"] for r in block),
                               min_bound=min(r["lower_bound"] for r in block),
                               min_error=min(errors), median_error=median(errors), max_error=max(errors)))
    same_subject = [r for r in rows if r["group"] in GROUPS[:2]]
    different = [r for r in rows if r["group"] in GROUPS[2:]]
    check((len(rows), len(same_subject), len(different)) == (80, 48, 32), "scope")
    predictions = dict(local=all(r["local_error"] <= 1e-5 for r in rows),
                       same=all(r["same_u"] and r["matrix_error"] <= 1e-5 for r in same_subject),
                       different=all(r["matrix_error"] > .1 for r in different))
    return dict(predictions=predictions, blocks=blocks)


def git_history():
    design = prior.original(f.REQUESTS)
    estimate = prior.original(f.PREDICTIONS)
    check(read(f.MARKER)["commit"] == design == prior.original(f.CODE) == prior.original(f.OUT / "DESIGN.md")
          == prior.original(f.CODE.with_name("audit_first_reconstruction.py")) == prior.git("rev-parse", estimate+"^")
          and prior.original(f.MARKER) == prior.original(f.DONE) == estimate, "prediction order")
    return estimate


def audit(data, history=False):
    locked = list(receipts())
    summary = verify(data["rows"], locked)
    check(summary == data["summary"] and is_commit(data["parent"]) and data["estimates"] == digest(f.PREDICTIONS)
          and datetime.fromisoformat(read(f.DONE)["utc"]) < datetime.fromisoformat(data["utc"]), "comparison summary")
    if history:
        check(git_history() == data["parent"] == prior.git("rev-parse", prior.original(RESULT) + "^"),
              "wrong comparison parent")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="verify local estimates and recompute metrics")
    parser.add_argument("--record", action="store_true", help="create the original comparison once, at estimate HEAD")
    parser.add_argument("--git-history", action="store_true")
    args = parser.parse_args()
    if args.record:
        check(args.model is not None and not RESULT.exists(), "record requires model and fresh file")
        parent = git_history()
        check(parent == prior.git("rev-parse", "HEAD"), "commit estimates before comparisons")
        locked = list(receipts())
        rows = list(measure(args.model, locked))
        data = dict(parent=parent, estimates=digest(f.PREDICTIONS), utc=prior.utc(),
                    summary=verify(rows, locked), rows=rows)
        audit(data)
        save(RESULT, data)
    else:
        data = read(RESULT)
        audit(data, args.git_history)
        if args.model is not None:
            check(list(measure(args.model, receipts())) == data["rows"], "local measurement drift")
    print(data["summary"]["predictions"])
    for row in data["summary"]["blocks"]:
        print(row)
