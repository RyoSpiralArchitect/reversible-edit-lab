"""Descriptive readout of the two supplied old-city candidates, no forward pass."""
import argparse
import csv
from hashlib import sha256
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_history as h
import twin_plan as t
from audit_native_history import load
from reuse_tools import check, digest, label, read, read_lines
from reversal_design import REF, save
from score_local_history import is_sha

CHANNELS = ("stored_b", "response", "residual")
VOCAB = 50257
OUT = t.OUT / "analysis"


def projected(response, b):
    check(response.shape == b.shape and response.ndim == 1 and np.isfinite(response).all()
          and np.isfinite(b).all() and b @ b > 0, "invalid columns")
    return response - b * ((b @ response)/(b @ b))


def design():
    reg = read(t.REG)
    cases = t.allocate(read(t.SPEC))
    mates = t.twins(cases)
    check(reg["protocol"]["cases"] == cases and reg["protocol"]["mates"] == mates, "pairing")
    archives = {}
    for stage, key in (("addition", "factors"), ("compile", "vectors")):
        path = t.OUT / (stage + ".jsonl")
        check(digest(path) == read(t.OUT / (stage + ".finished.json"))["sha256"], "stage digest")
        rows = read_lines(path)
        check([r["arm"] for r in rows] == reg["protocol"]["order"], "arm order")
        archives[stage] = {tuple(r["arm"]): r[key] for r in rows}
    for arm in t.p.arms(cases):
        name, ed = arm
        yield dict(group=cases[name]["group"], case=name, editor=ed, layer=h.layers(ed)[0],
                   city=cases[name]["A"]["target_new"]["str"].strip(),
                   other=cases[mates[name]]["A"]["target_new"]["str"].strip(),
                   bc=archives["addition"][arm], memo=archives["compile"][arm])


def measure(vector, tokens, own, other):
    # A fixed sum over the embedding dimension only. No layer norm or learned probe.
    scores = np.einsum("ij,j->i", tokens, vector, optimize=False)
    check(np.isfinite(scores).all(), "non-finite scores")
    margin = float(scores[own] - scores[other])
    return dict(own=float(scores[own]), other=float(scores[other]), margin=margin,
                rank=1+int(np.count_nonzero(scores > scores[own])))


def extract(model):
    from safetensors import safe_open
    from transformers import AutoTokenizer
    for name, value in REF["model_files"].items():
        check(digest(model / name) == value, "wrong local file " + name)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    with safe_open(model / "model.safetensors", framework="numpy") as f:
        tokens = f.get_tensor("wte.weight").astype(np.float64)
    check(tokens.shape == (VOCAB, 768), "vocabulary")
    for record in design():
        key = label((record["case"], record["editor"])) + ".npz"
        layer = record["layer"]
        columns = load(t.LOCAL / "addition" / key, record["bc"])
        raw = columns["Bv" + layer]
        record["B_digest"] = sha256(raw.tobytes()).hexdigest()
        b = raw[:, 0].astype(np.float64)
        archived = load(t.LOCAL / "compile" / key, record["memo"])[layer]
        record["response_digest"] = sha256(archived.tobytes()).hexdigest()
        response = archived.astype(np.float64)
        candidates = [tok.encode(" " + record[k], add_special_tokens=False) for k in ("city", "other")]
        check(all(len(x) == 1 for x in candidates) and candidates[0] != candidates[1], "candidate IDs")
        record["city_id"], record["other_id"] = [c[0] for c in candidates]
        for tag, vector in zip(CHANNELS, (b, response, projected(response, b)), strict=True):
            values = measure(vector, tokens, record["city_id"], record["other_id"])
            record.update({tag + "_" + k: v for k, v in values.items()})
        yield record


def signs(x):
    return dict(positive=sum(m > 0 for m in x), tie=x.count(0), negative=sum(m < 0 for m in x))


def summarize(rows):
    words = {}
    for plan, row in zip(design(), rows, strict=True):
        check(all(str(v) == str(row[k]) for k, v in plan.items()), "case, city or factor")
        check(is_sha(row["B_digest"]) and is_sha(row["response_digest"]), "digest")
        for key in ("city", "other"):
            token = int(row[key + "_id"])
            check(0 <= token < VOCAB and words.setdefault(row[key], token) == token, "inconsistent token")
        for channel in CHANNELS:
            own, other, margin = (float(row[channel + "_" + k]) for k in ("own", "other", "margin"))
            rank = int(row[channel + "_rank"])
            check(all(math.isfinite(x) for x in (own, other, margin)) and own - other == margin
                  and 1 <= rank <= VOCAB and (margin >= 0 or rank > 1), "margin or rank")
    check(len(words) == len(set(words.values())) == 16, "city coverage")
    result = {}
    for ed in ("rome", "memit"):
        sub = [r for r in rows if r["editor"] == ed]
        result[ed] = {}
        for tag in CHANNELS:
            margins = [float(r[tag + "_margin"]) for r in sub]
            ranks = [int(r[tag + "_rank"]) for r in sub]
            paired = []
            for group in range(1, 9):
                block = [m for r, m in zip(sub, margins, strict=True) if int(r["group"]) == group]
                check(len(block) == 2, "missing swap")
                paired.append(sum(block))
            result[ed][tag] = dict(records=signs(margins), assignments=signs(paired),
                                   rank_one=ranks.count(1), median_rank=median(ranks))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", type=Path, help="empty or new folder for local extraction")
    opt = parser.parse_args()
    check(bool(opt.model) == bool(opt.out), "pass both --model and --out to extract")
    if opt.model is not None:
        rows = list(extract(opt.model))
        result = summarize(rows)
        opt.out.mkdir(parents=True, exist_ok=True)
        with (opt.out / "readout.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        save(opt.out / "readout.json", result)
    else:
        with (OUT / "readout.csv").open() as f:
            result = summarize(list(csv.DictReader(f)))
        check(result == read(OUT / "readout.json"), "readout summary mismatch")
    print(result)


if __name__ == "__main__":
    main()
