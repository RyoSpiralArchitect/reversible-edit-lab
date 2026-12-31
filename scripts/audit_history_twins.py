"""Additional, post-registration checks. No fitting, generation or score changes."""
import argparse
import csv
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_history as h
import twin_plan as t
from audit_native_history import load, same
from check_history_release import matched_bound
from reuse_tools import check, digest, label, read_lines
from reversal_design import REF
from score_history_twins import receipts, verify_arm


def feasible(stats, direction=None):
    """Check that the donor cosine permits the archived matched displacement."""
    matched_bound(stats)
    a, p, cosine = (stats[k] for k in ("a", "projection", "donor_cos"))
    q = math.sqrt(max(0., a*a - p*p))
    check(a > 0 and abs(p) <= a and q > 0, "missing perpendicular response")
    # r is the projection of the true A onto the donor's unit perpendicular.
    # A dot unit(donor) = p * x + r * sqrt(1 - x**2), x in [-1,1].
    r = q - stats["error"]**2/(2*q)
    slack = 1e-8 * max(1., a)
    check(-math.hypot(p, min(0., r)) - slack <= a*cosine <= math.hypot(p, max(0., r)) + slack,
          "incompatible donor cosine")
    if direction is not None:
        x = direction["along"] / a
        check(abs(x) <= 1 + 1e-10 and
              abs(p*x + r*math.sqrt(max(0., 1-x*x)) - a*cosine) <= slack, "donor projection mismatch")


def geometry(rows):
    layers = 0
    for row in rows:
        names = h.layers(row["arm"][1])
        channels = row["variants"]
        # Paths may diverge after layer 0 of the edit, even for the same recipient.
        first = channels["matched"]["geometry"][names[0]]
        for m, z in channels.items():
            current = z["geometry"][names[0]]
            for key in ("a", "b", "donor", "projection", "radius", "donor_cos"):
                check(math.isclose(current[key], first[key], rel_tol=1e-8, abs_tol=1e-9),
                      "first edited layer mismatch: " + m)
        for i, n in enumerate(names):
            feasible(channels["matched"]["geometry"][n], None if i else channels["donor"]["geometry"][n])
            layers += 1
    return layers


def state(weights):
    result = sha256()
    for name, array in weights.items():
        result.update(name.encode())
        result.update(array.tobytes())
    return result.hexdigest()


def apply(weights, pairs, tag, layers):
    """Reconstruct the archived FP32 additions with NumPy from rank-one factors."""
    result = dict(weights)
    for name in layers:
        u, v = [pairs[tag + side + name] for side in "uv"]
        check(u.shape == (3072, 1) and v.shape == (768, 1) and u.dtype == v.dtype, "column layout")
        result[name] = weights[name] + (u * v.T).astype(np.float32)
    return result


def local(data, model):
    # Raw factors and logs are intentionally excluded from the public archive.
    from safetensors import safe_open
    from transformers import AutoTokenizer
    for file, pin in REF["model_files"].items():
        check(digest(model / file) == pin, "local pin " + file)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    with safe_open(model / "model.safetensors", framework="numpy") as f:
        base = {n: f.get_tensor(n.removeprefix("transformer.")) for n in h.layers("memit")}
    check(all(w.dtype == np.float32 for w in base.values()), "base precision")
    base_sha = state(base)
    outputs = columns = logs = written = 0
    for arm, evaluation in data["evaluate"].items():
        layers, key = h.layers(arm[1]), label(arm)
        check(evaluation["clean"]["state"] == base_sha, "uncertain base")
        for observation in [evaluation["clean"], *evaluation["pre"].values(), *evaluation["points"].values()]:
            check({k: tok.decode(ids) for k, ids in observation["ids"].items()} ==
                  {**observation["text"], **observation["controls"]}, "token mismatch")
            outputs += len(observation["ids"])
        for stage in ("history", "addition"):
            for suffix, code in data[stage][arm]["logs"].items():
                check(digest(t.LOCAL / "factors" / (key + "." + suffix + ".log")) == code, "training log")
                logs += 1

        def arrays(stage, field="factors"):
            return load(t.LOCAL / stage / (key + ".npz"), data[stage][arm][field])

        ab, bc, memo, locked = arrays("history"), arrays("addition"), arrays("compile", "vectors"), arrays("write")
        for archive, tags in ((ab, "AB"), (bc, "BC"), (locked, [m + "/" + k + "/" for m in t.METHODS for k in "BC"])):
            check(set(archive) == {tag + side + n for tag in tags for n in layers for side in "uv"} and
                  all(x.dtype == h.original_dtype(arm[1]) for x in archive.values()), "extra or rounded factors")
        check(set(memo) == set(layers) and sum(x.nbytes for x in memo.values()) == data["compile"][arm]["payload"],
              "memo fields")
        for n in layers:
            check(all(same(ab["B"+k+n], bc["B"+k+n]) for k in "uv"), "different retained B")
            check(same(memo[n], locked["replay/B/v"+n][:, 0]) and
                  sha256(memo[n].tobytes()).hexdigest() == data["compact"][arm]["output_sha256"][n],
                  "memo contents")
            columns += 1
        for method in t.METHODS:
            lock = data["write"][arm]["variants"][method]
            pre = apply(base, locked, method + "/B/", layers)
            post = apply(pre, locked, method + "/C/", layers)
            check(state(pre) == lock["pre"] and state(post) == lock["state"], "matrix replay drift")
            written += 2
    check((logs, columns, written, outputs) == (96, 64, 320, 20064), "incomplete local check")
    return dict(logs=logs, memo_columns=columns, installed_states=written, decoded=outputs)


def link_columns(data):
    """Check response and B digest joins across the two supplemental calculations."""
    with (t.OUT / "analysis/first_layer.csv").open() as f:
        first = {(r["case"+i], r["editor"]): r["Bv"+i] for r in csv.DictReader(f) for i in ("1", "2")}
    with (t.OUT / "analysis/readout.csv").open() as f:
        probes = {(r["case"], r["editor"]): r for r in csv.DictReader(f)}
    check(first.keys() == probes.keys() == data["compact"].keys(), "missing paired records")
    for arm, row in probes.items():
        check(row["B_digest"] == first[arm] and
              row["response_digest"] == data["compact"][arm]["output_sha256"][row["layer"]],
              "supplemental column references")
    return len(probes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-history", action="store_true")
    parser.add_argument("--model", type=Path, help="also check local factors, logs and cached tokenizer")
    opt = parser.parse_args()
    cases, _, data = receipts(opt.git_history)
    others = t.twins(cases)
    for name, editor in data["history"]:
        verify_arm(data, (name, editor), (others[name], editor))
    print("matched layers", dict(previous=geometry(read_lines(h.OUT / "write.jsonl")),
                                 twins=geometry(data["write"].values())))
    print("first-layer joins", link_columns(data))
    if opt.model is not None:
        print("local verification", local(data, opt.model))


if __name__ == "__main__":
    main()
