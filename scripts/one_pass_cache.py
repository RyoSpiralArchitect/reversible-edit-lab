"""Build the two immutable histories separately from prospective replay."""
import io
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import one_pass_plan as p
import run_bc
from develop_reuse import historical
from restore_reuse_a import HISTORY
from reuse_tools import add, check, digest, factors, label, old, pack, read, read_lines, unpack

FOLDER = p.LOCAL / "factors"


def archive(engine, path, pairs):
    arrays = {}
    for tag, values in pairs.items():
        arrays.update(pack(values, tag))
    with path.open("xb") as f:
        np.savez(f, **arrays)
    return digest(path)


def load(engine, path, expected, tags):
    check(digest(path) == expected, "factor drift")
    with np.load(path, allow_pickle=False) as data:
        pairs = {tag: unpack(engine, data, tag) for tag in tags}
        check(set(data.files) == {k for t, vals in pairs.items() for k in pack(vals, t)}, "unexpected data")
    return pairs


def undo(engine, before, edited, pairs):
    """Use the original exact rollback codec on each changed projection."""
    result = dict(edited)
    for n, (u, v) in reversed(list(pairs.items())):
        raw = before[n].numpy().T.copy()
        live = edited[n].numpy().T.copy()
        blob = engine.chain.pack_record(raw, live, v, u, "delta_exact")
        back = engine.chain.restore(live, engine.chain.arrays(io.BytesIO(blob)))
        result[n] = engine.torch.from_numpy(back.T.copy())
    check(engine.sha(result) == engine.sha(before), "failed rollback")
    return result


def cache(args, engine, tok, cases):
    FOLDER.mkdir()
    history = {tuple(r["arm"]): r for r in read_lines(HISTORY)}
    check(read(old.MANIFEST)["factors"] == old.factor_files(old.inputs()[0]), "changed historical cache")
    base = engine.load_model(args).state_dict()
    weights = {n: base[n] for n in engine.NAMES}

    def full(data):
        return engine.sha({**base, **data})

    with p.CACHE.open("x") as stream, patch.object(run_bc, "LOCAL", p.LOCAL):
        fit = run_bc.c_editor(args, engine, tok)
        for arm in p.arms(cases):
            key = label(arm)
            case = cases[arm[0]]
            for k in "ABC":
                check(len(tok.encode(case[k]["target_new"]["str"], add_special_tokens=False)) == 1,
                      "expected one-token target")
            novel = p.panel(arm[0]) == "novel"
            stale = (*arm, "stale")
            a = fit((*arm, "A"), case["A"], weights) if novel else historical(engine, stale, history[stale])
            after_a = add(engine, weights, a)
            b = fit((*arm, "AB"), case["B"], after_a) if novel else factors(engine, stale)[0]
            ab = add(engine, after_a, b)
            back_a = undo(engine, after_a, ab, b)
            restored = undo(engine, weights, back_a, a)
            states = dict(base=full(weights), after_a=full(after_a), after_ab=full(ab),
                          undo_b=full(back_a), restored=full(restored))
            check(states["base"] == states["restored"] and states["after_a"] == states["undo_b"],
                  "restoration mismatch")
            files = {}
            for path in ("stale", "fresh"):
                if not novel:
                    primary, c = factors(engine, (*arm, path))
                else:
                    primary = b if path == "stale" else fit((*arm, "B"), case["B"], restored)
                before = add(engine, restored, primary)
                if novel:
                    c = fit((*arm, path + "_C"), case["C"], before)
                after = add(engine, before, c)
                states[path] = dict(before=full(before), after=full(after), pre=engine.sha(before),
                                    native=engine.sha(after))
                if not novel:
                    expected = read(old.CACHE / (label((*arm, path)) + ".json"))
                    check(expected["after_a"] == states["after_a"] and expected["base"] == states["base"]
                          and expected["pre_full"] == states[path]["before"]
                          and expected["native_full"] == states[path]["after"], "old history mismatch")
                pairs = dict(B=primary, C=c)
                if path == "stale":
                    pairs["A"] = a
                files[path] = archive(engine, FOLDER / f"{key}.{path}.npz", pairs)
            engine.record(stream, dict(arm=arm, states=states, files=files, fits=5 if novel else 0))
            print("history", key, flush=True)
