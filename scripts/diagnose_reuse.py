"""B-only factor swaps. Fresh factors and old A are diagnostic controls."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reuse_tools import (add, bc, capture, check, digest, factors, inputs, label, old, plan, prior,
                         read, read_lines, reference, subject_prompt, unpack, worker_args)
from restore_reuse_a import HISTORY, LOCAL, OUT
from reversal_design import save

RAW = OUT / "observations.jsonl"
B_KEYS = ("B", "B_para0", "B_para1", "B_para2")
KEYS = (*B_KEYS, "A")
METHODS = ("ss", "fs", "sf", "ff", "direction", "radius", "orthogonal", "placebo", "transport", "full_A")


def cosine(x, y):
    x, y = x.ravel().astype(float), y.ravel().astype(float)
    return float((x @ y) / (np.linalg.norm(x) * np.linalg.norm(y)))


def alternatives(stale, fresh, a, x):
    """Orientations and norms are per layer, in the unmodified editor convention."""
    (u, v), (k, w), (h, t) = stale, fresh, a
    check(u.shape == k.shape == h.shape == (len(x), 1) and v.shape == w.shape == t.shape
          and v.ndim == 2 and v.shape[1] == 1, "invalid shapes")
    for tensor in (x, u, v, k, w, h, t):
        check(np.isfinite(tensor).all() and np.linalg.norm(tensor), "bad factor")
    value, target, context = (r.astype(float) for r in (v, w, t))
    s = np.linalg.norm(target) / np.linalg.norm(value)
    check(abs(x @ u[:, 0]) > 1e-10, "no B response")
    ratio = (x @ h[:, 0]) / (x @ u[:, 0])

    def remove(q):
        return value - q * (np.sum(q * value) / np.sum(q * q))

    methods = dict(ss=stale, fs=(k, v), sf=(u, w), ff=fresh)
    extras = dict(direction=target / s, radius=value * s, orthogonal=remove(context),
                  placebo=remove(np.roll(context, len(context) // 2, axis=0)),
                  transport=value + ratio * context)
    methods.update({name: (u, z.astype(v.dtype)) for name, z in extras.items()})
    methods["full_A"] = stale
    check(tuple(methods) == METHODS, "wrong treatments")
    return methods, dict(same_key=bool(np.array_equal(u, k)), same_value=bool(np.array_equal(v, w)),
                         key_cos=cosine(u, k), value_cos=cosine(v, w), A_cos=cosine(v, t),
                         value_ratio=float(s), context_ratio=float(ratio))


def effect(x, native, protected):
    """Measure response at fixed rows using actual CPU FP32 weight differences."""
    baseline = x @ native
    norm = np.linalg.norm(baseline, axis=1)
    check((norm > 0).all(), "zero response")
    final = x @ protected
    return dict(relative_error=(np.linalg.norm(final - baseline, axis=1) / norm).tolist(),
                response_ratio=(np.sum(final * baseline, axis=1) / norm ** 2).tolist())


def evaluate(engine, reader, case, bank, arm, locks, history):
    torch = engine.torch
    key = label(arm)
    path = LOCAL / "factors" / (key + ".npz")
    check(digest(path) == history["factors"], "A factor drift")
    with np.load(path, allow_pickle=False) as data:
        a = unpack(engine, data, "A")
    initial = add(engine, reader.base, a)
    prompts, target = bc.compiled(case, bank)
    encoded = {k: reader.tok.encode(prompts[k], add_special_tokens=False) for k in KEYS}
    templates = [case["B"]["prompt"], *bank["primary"]["bank"]["capital"]]
    request = [subject_prompt(reader.tok, t, case["B"]["subject"]) for t in templates]
    check([seq for seq, _ in request] == [encoded[k] for k in B_KEYS], "probe mismatch")
    tokens = {k: reader.tok.encode(target[k], add_special_tokens=False) for k in "BC"}
    check(all(len(t) == 1 for t in tokens.values()), "need one token")
    old.load_state(reader, reader.base)
    rows = capture(reader, torch, a, request)
    x = {n: np.stack([r[i] for r, (_, i) in zip(layer, request, strict=True)])
         for n, layer in rows.items()}
    response, codes = {}, {}
    for code, path_name in zip("sf", plan.PATHS, strict=True):
        alt = (*arm[:2], path_name)
        lock = locks[alt]
        raw, _ = factors(engine, alt)
        protected = reference(engine, alt, lock)["B1"]
        check(all(np.array_equal(v, protected[n][1]) for n, (_, v) in raw.items()), "value drift")
        states = [add(engine, reader.base, pairs) for pairs in (raw, protected)]
        check([engine.sha(w) for w in states] == [lock["pre"][bit] for bit in "01"], "reference B drift")
        codes[code] = {"0": raw, "1": protected}
        response[code] = {n: effect(x[n], *((w[n] - reader.base[n]).numpy() for w in states)) for n in a}
    points, comparison = {}, {}
    for bit in "01":
        variants = {n: alternatives(codes["s"][bit][n], codes["f"][bit][n], a[n], x[n][0]) for n in a}
        comparison[bit] = {n: v[1] for n, v in variants.items()}
        points[bit] = {}
        for method in METHODS:
            state = add(engine, initial if method == "full_A" else reader.base,
                        {n: v[0][method] for n, v in variants.items()})
            old.load_state(reader, state)
            z, lp = engine.generate(reader.gpu, reader.tok, encoded, KEYS)
            z["state"] = engine.sha(state)
            z["margin"] = {k: t["margin"] for k, t in old.first_step(
                lp, encoded, {k: t[0] for k, t in tokens.items()}).items()}
            points[bit][method] = z
    return dict(arm=arm[:2], response=response, comparison=comparison, points=points)


def main():
    args = worker_args(argparse.ArgumentParser(description=__doc__))
    cases, runtime, locks = inputs()
    history = read_lines(HISTORY)
    check(read(OUT / "history.finished.json")["sha256"] == digest(HISTORY)
          and [tuple(r["arm"]) for r in history] == [a for a in plan.arms(cases) if a[2] == "stale"],
          "bad history")
    bank = read(bc.OUT / "prompts.json")
    check(digest(bc.OUT / "prompts.json") == read(bc.MANIFEST)["bank_sha256"], "bank drift")
    save(OUT / "diagnose.started.json", dict(utc=prior.utc(), commit=prior.git("rev-parse", "HEAD"),
                                            runtime=runtime, methods=METHODS))
    with prior.worker(args, old.CACHE, cases) as (engine, tok):
        check(engine.runtime() == runtime, "changed environment")
        reader = engine.Reader(args, tok)
        with RAW.open("x") as stream, engine.torch.no_grad():
            for record in history:
                arm = tuple(record["arm"])
                row = evaluate(engine, reader, cases[arm[0]], bank, arm, locks, record)
                engine.record(stream, row)
                print(label(arm), flush=True)
    save(OUT / "diagnose.finished.json", dict(utc=prior.utc(), sha256=digest(RAW)))


if __name__ == "__main__":
    main()
