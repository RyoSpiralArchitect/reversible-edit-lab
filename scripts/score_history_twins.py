"""Offline paired test of substituting a different history of the same subject."""
import argparse
from collections import Counter
import csv
from datetime import datetime
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_bc
import local_history as h
import one_pass_plan as p
import twin_plan as t
from edit_c_observations import succeeds
from check_history_release import matched_bound
from reuse_measure import counts
from reuse_tools import bc, check, digest, prior, read, read_lines
from reversal_design import save
from score_local_history import is_sha, paired_scores, validate_lock
from score_one_pass import is_far
from tabulate_local_history import is_commit

PREDICTIONS = {"identity": ("matched", "donor"), "strength": ("boost", "without_a")}
PHASES = ("B_pre", "B_final")


def receipts(git=False):
    cases = t.allocate(read(t.SPEC))
    reg = read(t.REG)
    check(reg["protocol"] == t.protocol(cases) and is_commit(reg["commit"]), "design mismatch")
    path = t.OUT / "questions.json"
    forms = read(path)
    check(digest(path) == reg["prompts_sha256"] and
          t.plan.fingerprint(t.seal(cases, forms)) == reg["sealed"], "stimulus mismatch")
    times = [reg["utc"]]
    if git:
        parent = prior.original(t.REG)
        check(prior.git("rev-parse", parent + "^") == reg["commit"], "registration ancestry")
    data = {}
    for step in t.STEPS:
        file = t.OUT / (step + ".jsonl")
        begin, end = [t.OUT / f"{step}.{k}.json" for k in ("started", "finished")]
        start, finish = read(begin), read(end)
        check(is_commit(start["commit"]) and finish["sha256"] == digest(file), "broken stage")
        times.extend([start["utc"], finish["utc"]])
        rows = read_lines(file)
        check([r["arm"] for r in rows] == reg["protocol"]["order"], "arm schedule")
        data[step] = {tuple(r["arm"]): r for r in rows}
        if git:
            commit = prior.original(file)
            check(prior.git("rev-parse", commit + "^") == start["commit"] == parent and
                  prior.original(begin) == prior.original(end) == commit, "stage ancestry")
            parent = commit
    if git:
        check(prior.original(path) == parent, "release order")
    ts = [datetime.fromisoformat(x) for x in times]
    check(all(x < y for x, y in zip(ts, ts[1:])), "stage order")
    return cases, t.bank(forms), data


def verify_arm(data, arm, mate):
    ab, comp, bc_row, compact, lock = [data[k][arm] for k in t.STEPS[:-1]]
    state = ab["states"]
    layers = h.layers(arm[1])
    check(set(state) == {"base", "after_a", "after_ab", "undo_b", "restored"} and
          set(bc_row["states"]) == {"base", "pre", "after_c"} and
          all(is_sha(v) for row in (ab, bc_row) for v in row["states"].values()), "state coverage")
    check(state["base"] == state["restored"] == bc_row["states"]["base"] and
          state["after_a"] == state["undo_b"] and len(set(state.values())) == 3 and
          len(set(bc_row["states"].values())) == 3, "rollback mismatch")
    check(set(ab["logs"]) == {"A", "AB"} and set(bc_row["logs"]) == {"C"} and
          all(is_sha(v) for row in (ab, bc_row) for v in row["logs"].values()), "fit receipts")
    check(ab["factors"] == comp["history"] == lock["recipient"] and comp["vectors"] == compact["vectors"]
          and comp["payload"] == h.payload(arm[1])["A"] // 5 and
          bc_row["factors"] == compact["inputs"] == lock["inputs"] and
          lock["twin"] == data["history"][mate]["factors"] != lock["recipient"] and
          all(is_sha(v) for v in (ab["factors"], comp["vectors"], bc_row["factors"], lock["factors"])),
          "factor or donor mismatch")
    check(tuple(lock["variants"]) == t.METHODS and list(compact["output_sha256"]) == layers and
          all(is_sha(v) for v in compact["output_sha256"].values()), "methods or layers")
    residual = validate_lock("memo", dict(compact, geometry={n: {} for n in layers}), layers)
    for m, record in lock["variants"].items():
        residual = max(residual, validate_lock(m, record, layers))
        if m == "matched":
            for values in record["geometry"].values():
                matched_bound(values)
    return residual, {k: int(compact[k] == lock["variants"]["replay"][k]) for k in ("pre", "state")}


def competing_answers(pre, final, own, donor):
    """Whose prior city, if either, starts a B completion?"""
    out = {}
    for phase, obs in (("pre", pre), ("final", final)):
        for role, word in (("own", own), ("donor", donor)):
            prefix = role + "_A_on_B_" + phase
            out[prefix] = int(succeeds({"text": obs["text"]["B"]}, word))
            out[prefix + "_para"] = sum(succeeds({"text": obs["text"][f"B_para{i}"]}, word)
                                         for i in range(3))
    return out


def row_scores(clean, pre, final, targets, gold):
    z = counts(clean, pre, final, targets, gold)
    z["both"] = z["passed"] * z["chain_passed"]
    z["perfect"] = int(z["joint"] and z["B_para"] == z["C_para"] == 3)
    z["all_kept"] = int(all(z[g + "_kept"] == z[g + "_eligible"] for g in bc.GROUPS))
    z["all_criteria"] = z["both"] * z["perfect"] * z["all_kept"]
    for phase, obs in (("B_pre", pre), ("B_final", final), ("C_final", final)):
        keys = [phase[0] + "_para" + str(i) for i in range(3)]
        for i, key in enumerate(keys):
            z[phase + str(i)] = int(obs["prefix"][key])
        z[phase + "_margin"] = median(obs["first"][k]["margin"] for k in keys)
    for g in bc.GROUPS:
        keys = [k for k in gold if is_far(k) == (g == "far")]
        z[g + "_clean_kl"] = median(final["clean_kl"][k] for k in keys)
        z[g + "_incremental_kl"] = median(final["kl"][k] for k in keys)
    return z


def totals(rows):
    result = {}
    for m in t.METHODS:
        sub = [r for r in rows if r["method"] == m]
        stats = {"n": len(sub)}
        for k, v in sub[0].items():
            if k.endswith(("_kl", "_margin")):
                stats["median_" + k] = median(r[k] for r in sub)
            elif k != "group" and isinstance(v, int) and not k.endswith(("0", "1", "2")):
                stats[k] = sum(r[k] for r in sub)
        result[m] = stats
    return result


def compare(rows):
    pairs, groups = {}, []
    for editor in t.plan.EDITORS:
        sub = [row for row in rows if row["editor"] == editor]
        pairs[editor] = {}
        for m in t.METHODS[:-1]:
            result = paired_scores(sub, m)
            pairs[editor][m] = result
            for phase in PHASES:
                changes = []
                for group in range(1, 9):
                    block = [r for r in sub if r["group"] == group]
                    d = paired_scores(block, m)[phase]
                    check(d["n"] == 6, "incomplete twin")
                    groups.append(dict(editor=editor, baseline=m, phase=phase, group=group, **d))
                    changes.append(d["delta"])
                check(sum(changes) == result[phase]["delta"] and result[phase]["n"] == 48, "pairing")
                result[phase]["groups"] = dict(positive=sum(x > 0 for x in changes), tie=changes.count(0),
                                               negative=sum(x < 0 for x in changes))
    return pairs, groups


def prediction(pairs, valid):
    return {k: all(pairs[e][m][phase]["delta"] > 0 for e in t.plan.EDITORS
                   for m in methods for phase in PHASES) if valid else None
            for k, methods in PREDICTIONS.items()}


def analyze(git=False):
    cases, bank, data = receipts(git)
    gold, mates = bc.answers(bank), t.twins(cases)
    base = read_lines(p.RAW)[0]["clean"]
    rows, clean_ids, decoded, states = [], {}, {}, Counter()
    drift, residual, sequences = 0, 0., 0
    check(len({r["states"]["base"] for r in data["history"].values()}) == 1, "full base drift")
    for arm in p.arms(cases):
        name, editor = arm
        case = cases[name]
        r, matches = verify_arm(data, arm, (mates[name], editor))
        residual = max(residual, r)
        states.update(matches)
        raw = data["evaluate"][arm]
        clean = raw["clean"]
        _, target = bc.compiled(case, bank)
        analyze_bc.validate(clean, target, base["state"], 0, decoded)
        sequences += len(clean["ids"])
        for k in gold:
            drift += int(clean_ids.setdefault(k, clean["ids"][k]) != clean["ids"][k])
        check(tuple(raw["pre"]) == tuple(raw["points"]) == t.METHODS, "observation coverage")
        for m, lock in data["write"][arm]["variants"].items():
            pre, final = raw["pre"][m], raw["points"][m]
            analyze_bc.validate(pre, target, lock["pre"], 1, decoded)
            analyze_bc.validate(final, target, lock["state"], 2, decoded)
            sequences += len(pre["ids"]) + len(final["ids"])
            stats = row_scores(clean, pre, final, target, gold)
            stats.update(competing_answers(pre, final, target["A"], cases[mates[name]]["A"]["target_new"]["str"]))
            rows.append(dict(group=case["group"], case=name, relation=case["relation"],
                             editor=editor, method=m, **stats))
    check(len(rows) == 160 and sequences == 20064 and len(clean_ids) == 48, "incomplete readout")
    pairs, groups = compare(rows)
    verdict = prediction(pairs, drift == 0 and residual <= 1e-6)
    verdict["storage"] = states["pre"] == states["state"] == 32
    summary = dict(verdict=verdict, max_residual=residual, compact_matches=dict(states),
                   clean_drift=drift, clean_control_differences_from_19=sum(
                       ids != base["ids"][k] for k, ids in clean_ids.items()), continuations=sequences,
                   totals={"all": totals(rows), **{s: totals([r for r in rows if s in (r["editor"], r["relation"])])
                          for s in (*t.plan.EDITORS, "same_relation", "different_relation")}}, replay_vs=pairs)
    return summary, {"arms": rows, "groups": groups}


def export(path, git):
    summary, tables = analyze(git)
    path.mkdir(parents=True)
    save(path / "summary.json", summary)
    for name, rows in tables.items():
        with (path / (name + ".csv")).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(summary["verdict"], summary["compact_matches"], summary["max_residual"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--git-history", action="store_true")
    args = parser.parse_args()
    export(args.out, args.git_history)
