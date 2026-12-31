"""Estimate the original first-layer update from the clean model, retained B and r."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_history as h
import one_pass_plan as p
import run_native_history as native
import twin_plan as t
from restore_reuse_a import LOCAL as PREP
from reuse_tools import old, bc, check, digest, label, prior, read, read_lines, subject_prompt, worker_args
from reversal_design import save
from run_one_pass import active

OUT = p.ROOT / "results/20270101_first_layer_reconstruction"
LOCAL = p.ROOT / "work" / OUT.name
REQUESTS = OUT / "requests.json"
PREDICTIONS = OUT / "estimates.jsonl"
MARKER = OUT / "estimate.started.json"
DONE = OUT / "estimate.finished.json"
CODE = Path(__file__).resolve()
LAYERS = h.layers("memit")[:2]


def request_table():
    twins, earlier = read(t.REG)["protocol"], read(p.MANIFEST)
    runtime = read(native.OUT / "prepare.finished.json")["runtime"]
    check(twins["runtime"] == runtime == read(native.OUT / "apply.finished.json")["runtime"], "runtime disagreement")
    rows = []
    for twin, cases, path in ((True, twins["cases"], t.OUT / "compact.jsonl"),
                              (False, earlier["cases"], native.OUT / "apply.jsonl")):
        for arm, receipt in zip(p.arms(cases), read_lines(path), strict=True):
            check(list(arm) == receipt["arm"], "order drift")
            layer = h.layers(arm[1])[0]
            bc = receipt["inputs"] if twin else receipt["inputs"]["arrays"]
            question = {k: cases[arm[0]]["B"][k] for k in ("prompt", "subject")}
            rows.append(dict(arm=list(arm), question=question, twin=twin, layer=layer,
                             bc=bc, memo=receipt["vectors"], response=receipt["output_sha256"][layer]))
    check(len(rows) == len({tuple(r["arm"]) for r in rows}) == 80, "incomplete inputs")
    return dict(order=rows, runtime=runtime, batch=list(h.SHAPE),
                code=digest(CODE), design=digest(OUT / "DESIGN.md"))


def retained(row):
    """Select the original first B columns, never the newly routed columns."""
    root, vectors = ((t.LOCAL / "addition", t.LOCAL / "compile") if row["twin"] else
                     (native.LOCAL / "BC", native.LOCAL / "vectors"))
    path = label(row["arm"]) + ".npz"
    n = row["layer"]
    check(digest(root / path) == row["bc"] and digest(vectors / path) == row["memo"], "input archive drift")
    with np.load(root / path, allow_pickle=False) as store, np.load(vectors / path, allow_pickle=False) as memo:
        u, v, r = store["Bu"+n], store["Bv"+n], memo[n]
    check(u.shape == (3072, 1) and v.shape == (768, 1) and r.shape == (768,)
          and u.dtype == v.dtype == r.dtype == h.original_dtype(row["arm"][1])
          and sha256(r.tobytes()).hexdigest() == row["response"], "wrong retained columns")
    return u[:, 0], v[:, 0], r


def infer(x, u, v, r):
    check(x.ndim == v.ndim == 1 and x.shape == u.shape and v.shape == r.shape
          and x.dtype == np.float64 and u.dtype == v.dtype == r.dtype and v.dtype in (np.float32, np.float64)
          and all(np.isfinite(a).all() for a in (x, u, v, r)), "invalid estimate inputs")
    g = float(x @ u)
    check(np.isfinite(g) and abs(g) > 1e-10, "degenerate B response")
    local = r.astype(float) - g * v.astype(float)
    estimate = (local / g).astype(v.dtype)
    check(np.isfinite(estimate).all(), "non-finite estimate")
    return g, local, estimate


def restricted():
    return [p.OUT, p.LOCAL, t.OUT, native.OUT, h.OUT, h.LOCAL, native.LOCAL / "AB",
               t.LOCAL / "history", t.LOCAL / "factors", t.LOCAL / "write", t.VAULT,
            PREP, old.CACHE, old.WORK, bc.LOCAL, bc.previous.LOCAL]


def protect():
    """Deny known sources of A and evaluation data, checking representative reads."""
    folders = restricted()
    if "--guarded" not in sys.argv:
        check(not prior.git("status", "--porcelain"), "commit before estimating")
        scope = " ".join(f"(subpath {json.dumps(str(f.resolve()))})" for f in folders)
        policy = "(version 1)(allow default)(deny file-read* file-write* " + scope + ")"
        os.execv("/usr/bin/sandbox-exec", ["sandbox-exec", "-p", policy, sys.executable,
                                          "-I", *sys.argv, "--guarded"])
    for f in folders:
        try:
            os.listdir(f)
        except PermissionError:
            continue
        raise RuntimeError("expected denied access: " + f.name)
    return len(folders)


def capture(engine, reader, request):
    ids, index = subject_prompt(reader.tok, request["prompt"], request["subject"])
    check(len(ids) <= h.SHAPE[1], "layout")
    torch = engine.torch
    batch = torch.full(h.SHAPE, reader.tok.eos_token_id, device="mps", dtype=torch.long)
    batch[0, :len(ids)] = torch.tensor(ids, device="mps")
    rows, handles = {}, []

    def hook(n):
        def collect(_, args):
            check(n not in rows and args[0].dtype == torch.float32 and args[0].shape[:2] == h.SHAPE, "layer")
            rows[n] = args[0][0, index].detach().cpu().double().numpy()
        return collect

    try:
        for n in LAYERS:
            layer = reader.gpu.get_submodule(n.removesuffix(".weight"))
            handles.append(layer.register_forward_pre_hook(hook(n)))
        reader.gpu.transformer(input_ids=batch, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    check(list(rows) == LAYERS and all(x.shape == (3072,) for x in rows.values()), "missing first inputs")
    return rows


def estimate(args):
    blocked = protect()
    manifest = read(REQUESTS)
    head = prior.git("rev-parse", "HEAD")
    check(prior.original(REQUESTS) == head
          and manifest["code"] == digest(CODE) and manifest["design"] == digest(OUT / "DESIGN.md")
          and manifest["batch"] == list(h.SHAPE), "expected committed design")
    LOCAL.mkdir()
    save(MARKER, dict(commit=head, requests=digest(REQUESTS), utc=prior.utc(), blocked=blocked))
    inputs = {}
    with prior.worker(args, LOCAL, {}) as (engine, tok), engine.torch.no_grad(), PREDICTIONS.open("x") as stream:
        check(engine.runtime() == manifest["runtime"], "runtime drift")
        reader = engine.Reader(args, tok)
        for row in manifest["order"]:
            request = row["question"]
            key = (request["prompt"], request["subject"])
            if key not in inputs:
                inputs[key] = capture(engine, reader, request)
            x = inputs[key][row["layer"]]
            u, v, r = retained(row)
            gain, _, column = infer(x, u, v, r)
            path = LOCAL / (label(row["arm"]) + ".npz")
            with path.open("xb") as f:
                np.savez(f, x=x, estimate=column)
            record = dict(arm=row["arm"], gain=gain, x=sha256(x.tobytes()).hexdigest(),
                          u=sha256(u.tobytes()).hexdigest(), v=sha256(column.tobytes()).hexdigest(),
                          estimate=digest(path))
            engine.record(stream, record)
        check(len(inputs) == 32 and active(engine, reader) == engine.sha(reader.base), "capture drift")
    save(DONE, dict(utc=prior.utc(), captures=len(inputs), sha256=digest(PREDICTIONS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:] == ["plan"]:
        save(REQUESTS, request_table())
    else:
        parser.add_argument("step", choices=("estimate",), help="run plan without arguments first")
        estimate(worker_args(parser))
