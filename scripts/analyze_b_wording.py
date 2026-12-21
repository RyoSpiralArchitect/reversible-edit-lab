"""Audit the exposed wording test and compute all paired contrasts without GPT-2."""
import argparse
from collections import Counter
import csv
from itertools import product
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_b_wording as task
from audit_edit_c_followup import succeeds
from reuse_tools import check, digest, read, read_lines
from reversal_design import save

p = task.p
METHODS = ["clean", *(m + "_" + stage for m in p.MAIN for stage in ("B", "BC"))]
AXES = {"frame": tuple(task.FRAMES), "marker": task.MARKERS, "ending": tuple(task.ENDINGS)}
ORIGINAL = task.REFERENCE


def validate(z, k, row, target):
    ids, text, q = z["ids"][k], z["text"][k], z["first"][k]
    check(1 <= len(ids) <= 6 and all(type(t) == int and 0 <= t <= 50256 for t in ids)
          and 50256 not in ids[:-1] and (len(ids) == 6 or ids[-1] == 50256), "bad continuation")
    check(all(math.isfinite(q[t]) and q[t] <= 0 for t in ("target", "the", "other_lp"))
          and q["other"] != row["target"] and q["target"] - q["other_lp"] == q["margin"]
          and q["other_lp"] >= q["the"], "competitor drift")
    check(ids[0] in (row["target"], q["other"])
          and (q["margin"] == 0 or (ids[0] == row["target"]) == (q["margin"] > 0)), "winner mismatch")
    hit = succeeds({"text": text}, target)
    check(not hit or ids[0] == row["target"], "hit without target")
    return dict(hit=int(hit), first=int(ids[0] == row["target"]), the_first=int(ids[0] == row["the"]),
                **q)


def verify():
    receipt, end = [read(task.OUT / f"{step}.json") for step in ("started", "finished")]
    manifest = read(p.MANIFEST)
    cases = p.verify(manifest)
    check(receipt["utc"] < end["utc"] and receipt["sources"] == task.sources()
          and receipt["runtime"] == manifest["runtime"] and digest(task.RAW) == end["sha256"], "receipt drift")
    bank = read(p.OUT / "prompts.json")
    results, changes = [], []
    repeated = 0
    data = zip(p.arms(cases), read_lines(p.LOCK), read_lines(p.RAW), read_lines(task.RAW), strict=True)
    for arm, lock, old, r in data:
        name, editor = arm
        case = cases[name]
        target = case["B"]["target_new"]["str"]
        qs = task.prompts(case, bank)
        check(list(arm) == lock["arm"] == old["arm"] == r["arm"] and list(r["prompts"]) == list(qs)
              and list(r["points"]) == METHODS and r["the"] != r["target"], "wrong panel")
        missed = not old["points"]["replay"]["prefix"]["B_para0"]
        for method, point in r["points"].items():
            if method == "clean":
                sha, ref = receipt["clean"], old["clean"]
            else:
                m, stage = method.rsplit("_", 1)
                sha = lock["variants"][m]["pre" if stage == "B" else "state"]
                ref = old["pre" if stage == "B" else "points"][m]
            check(sha == point["state"] == ref["state"] and
                  all(list(point[k]) == list(qs) for k in ("text", "ids", "first")), "point drift")
            for k, ref_key in task.REPEATS.items():
                repeated += 1
                if point["ids"][k] != ref["ids"][ref_key] or point["text"][k] != ref["text"][ref_key]:
                    changes.append([name, editor, method, k])
            for k in qs:
                results.append(dict(panel=p.panel(name), case=name, editor=editor, earlier_miss=int(missed),
                                    method=method, key=k, **validate(point, k, r, target)))
    return results, {"repeated": repeated, "drift": changes}


def pairs(axis, pooled):
    """Match the unchanged coordinates. The original slice has one contrast."""
    levels = [v if pooled or k == axis else v[:1] for k, v in AXES.items()]
    for base in product(*levels):
        j = list(AXES).index(axis)
        if base[j] == AXES[axis][0]:
            other = list(base)
            other[j] = AXES[axis][1]
            yield "_".join(base), "_".join(other)


def difference(items):
    items = list(items)
    check(items, "empty comparison")
    changes = Counter((a["hit"], b["hit"]) for a, b in items)
    gains = [(a, b) for a, b in items if a["hit"] < b["hit"]]
    result = dict(n=len(items), gained=changes[0, 1], lost=changes[1, 0],
                  net=changes[0, 1] - changes[1, 0], kept=changes[1, 1], missed=changes[0, 0])
    for key in ("margin", "target", "other_lp", "the"):
        result[key + "_delta"] = median(b[key] - a[key] for a, b in items)
    for key, subset in (("all", items), ("gained", gains)):
        result[key + "_target_up"] = sum(b["target"] > a["target"] for a, b in subset)
        result[key + "_competitor_down"] = sum(b["other_lp"] < a["other_lp"] for a, b in subset)
        result[key + "_both"] = sum(b["target"] > a["target"] and b["other_lp"] < a["other_lp"]
                                    for a, b in subset)
    return result

def contrasts(rows):
    index = {(r["case"], r["editor"], r["method"], r["key"]): r for r in rows}
    keys = list(dict.fromkeys(r["key"] for r in rows))
    arms = list(dict.fromkeys((r["case"], r["editor"]) for r in rows))
    check(len(index) == len(rows) == len(arms) * len(keys) * len(METHODS), "missing or repeated row")
    out, totals, fresh = [], [], []
    for split in ("all", "rome", "memit", "wording", "novel", "prior_miss", "prior_hit"):
        selected = [a for a in arms if split in ("all", a[1], p.panel(a[0]), "prior_miss" if
                    index[(*a, "replay_BC", ORIGINAL)]["earlier_miss"] else "prior_hit")]
        check(selected, "empty split")
        for method in METHODS:
            for k in keys:
                z = [index[(*a, method, k)] for a in selected]
                totals.append(dict(split=split, method=method, key=k, n=len(z),
                                   **{h: sum(r[h] for r in z) for h in ("hit", "first", "the_first")},
                                   **{t: median(r[t] for r in z) for t in ("target", "other_lp", "the", "margin")}))
            for axis, pooled in product(AXES, (False, True)):
                data = ((index[(*arm, method, x)], index[(*arm, method, y)])
                        for x, y in pairs(axis, pooled) for arm in selected)
                out.append(dict(split=split, method=method, axis=axis, pooled=int(pooled), **difference(data)))
        for stage, k in product(("B", "BC"), keys):
            data = ((index[(*a, "fresh_" + stage, k)], index[(*a, "replay_" + stage, k)]) for a in selected)
            fresh.append(dict(split=split, stage=stage, key=k, **difference(data)))
    return {"contrasts.csv": out, "totals.csv": totals, "replay_vs_fresh.csv": fresh}


def predict(table):
    focal = {r["axis"]: r for r in table if r["split"] == "all" and r["method"] == "replay_BC"
             and not r["pooled"]}
    cue = focal["ending"]
    return dict(net_gain_leads=cue["net"] > max(0, focal["frame"]["net"], focal["marker"]["net"]),
                positive_margin=cue["margin_delta"] > 0)


def decode(model):
    """Check all prompt and continuation IDs locally, with no neural forward."""
    from transformers import AutoTokenizer
    from reversal_design import REF
    for name, sha in REF["model_files"].items():
        check(digest(model / name) == sha, "model pin")
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    bank = read(p.OUT / "prompts.json")
    cases = read(p.MANIFEST)["cases"]
    count = 0
    for r in read_lines(task.RAW):
        case = cases[r["arm"][0]]
        check(r["prompts"] == task.encode(tok, case, bank) and tok.decode([r["the"]]) == " the"
              and tok.decode([r["target"]]) == case["B"]["target_new"]["str"], "encoding mismatch")
        for point in r["points"].values():
            for k, ids in point["ids"].items():
                q = point["first"][k]
                check(tok.decode(ids) == point["text"][k] and tok.decode([q["other"]]) == q["competitor"],
                      "decode mismatch")
                count += 1
    print(count, "continuations and top competitors decoded")


def export(out):
    rows, evidence = verify()
    tables = {"queries.csv": rows}
    if evidence["drift"]:
        evidence["withheld"] = "reference drift"
    else:
        tables.update(contrasts(rows))
        evidence.update(predict(tables["contrasts.csv"]))
    out.mkdir(parents=True)
    for name, table in tables.items():
        with (out / name).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(table)
    save(out / "summary.json", evidence)
    print(evidence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--decode", type=Path)
    args = parser.parse_args()
    if args.decode:
        decode(args.decode)
    export(args.out)
