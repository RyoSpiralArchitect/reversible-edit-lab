"""Recompute paired readouts from frozen guard-B observations, without a model."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_guard_b as run
from audit_edit_c_followup import succeeds
from edit_c_observations import PANELS, PROBES, score, validate_ids
from reversal_design import (DEV, LIMITS, check, digest, prefixes, probes,
                             read, read_lines, save, violations)

BANKS = ("dev", "wording")
B_PARAS = [f"B_para{i}" for i in range(3)]


def intrusion(point, targets, key="B"):
    return succeeds({"text": point["text"][key]}, targets["C"])


def validate_output(point, targets, state=None):
    validate_ids(point["ids"])
    check(point["prefix"] == prefixes(point["text"], targets), "prefix mismatch")
    check(set(point["first"]) == set(targets) - {"A"}, "incomplete first-step panel")
    for row in point["first"].values():
        check(set(row) == {"B", "C", "margin"} and max(row["B"], row["C"]) <= 0
              and all(math.isfinite(v) for v in row.values()), "invalid log probabilities")
    if state is not None:
        check(point["state"] == state, "state drift")
        check(set(point["kl"]) == PROBES and all(math.isfinite(v) and v >= -1e-10
                                                  for v in point["kl"].values()), "invalid KL")


def readout(before, native, point, targets, original_loss):
    medians = {g: median(point["kl"][f"{g}{i}"] for i in range(n)) for g, n in PANELS.items()}
    obs = score(targets, before, point, medians)
    s = obs.scores
    failed = violations(obs, LIMITS)
    pre, post = before["prefix"], point["prefix"]
    leak, original = intrusion(point, targets), intrusion(native, targets)
    eligible = {k for k in B_PARAS if pre[k]}
    native_lost = {k for k in eligible if intrusion(native, targets, k)}
    lost = {k for k in eligible if intrusion(point, targets, k)}
    lp = point["first"]["B"]
    return dict(**s, joint=int(obs.joint), A_present=int(obs.a_after),
                A_before=int(obs.a_before), near_changed=s["geo_changed"] + s["lang_changed"],
                B_before=int(pre["B"]), B_retained=int(pre["B"] and post["B"]),
                B_to_C=int(leak), B_lost_to_C=int(pre["B"] and leak),
                new_intrusion=int(leak and not original),
                cohort=int(original_loss), rescued=int(original_loss and obs.joint),
                persistent=int(original_loss and leak),
                recovered_B_only=int(original_loss and post["B"] and not post["C"]),
                other_wrong=int(original_loss and not post["B"] and not leak),
                B_para_before=len(eligible), B_para_retained=sum(post[k] for k in eligible),
                B_para_to_C=sum(intrusion(point, targets, k) for k in B_PARAS),
                B_para_lost_to_C=len(lost), B_para_rescued=sum(post[k] for k in native_lost),
                B_para_persistent=len(lost & native_lost), B_para_new=len(lost - native_lost),
                joint_paras=int(obs.joint and min(s["B_para"], s["C_para"]) >= 1),
                passed=int(not failed), failures=" ".join(failed),
                B_first_same=int(before["ids"]["B"][0] == point["ids"]["B"][0]),
                B_all_same=int(before["ids"]["B"] == point["ids"]["B"]),
                B_kl=point["kl"]["B"], C_kl=point["kl"]["C"],
                B_gap=lp["B"] - lp["C"], B_margin=lp["margin"],
                C_margin=point["first"]["C"]["margin"])


def compare_reference(dev, archive, targets):
    """Keep ID drift visible. Never redefine membership using new outputs."""
    changed, differences = {}, []
    for name, gain in (("before", None), ("native", 1), ("half", 0.5)):
        if gain is None:
            old, new = archive["before"], dev["before"]
        else:
            old, = [z for z in archive["points"] if z["C_gain"] == gain and z["B_boost"] == 0]
            new = dev["points"][name]
            check(new["state"] == old["state"], "archived state mismatch")
            differences.extend(abs(old["kl"][k] - new["kl"][k]) for k in PROBES)
        check(prefixes(old["text"], targets) == old["prefix"], "prior prefix drift")
        changed[name] = sum(old["ids"][k] != new["ids"][k] for k in PROBES)
        check(bool(changed[name]) or old["text"] == new["text"], "text drift without ID drift")
        if name == "native":
            original_loss = archive["before"]["prefix"]["B"] and intrusion(old, targets)
    return original_loss, changed, max(differences)


def verify_receipts():
    cases, runtime = run.inputs()
    m = read(run.MANIFEST)
    keys = list(cases)
    check(m["source"] == run.sources() and m["runtime"] == runtime and m["cases"] == keys
          and m["methods"] == list(run.METHODS) and m["primary"] == "guard"
          and m["decoy"] == dict(zip(keys, keys[1:] + keys[:1])), "design drift")
    times = [m["utc"]] + [read(run.OUT / f"{step}.{stage}.json")["utc"]
                          for step in ("write", "evaluate") for stage in ("started", "finished")]
    check(all(a < b for a, b in zip(times, times[1:])), "stage order")
    envelope = read(run.OUT / "sealed.json")
    path = run.OUT / "prompts.json"
    check(m["bank_sha256"] == digest(path) and read(path) == envelope["bank"], "bank byte drift")
    check(run.plan.fingerprint(envelope) == m["sealed"]
          and run.seal(cases, envelope["bank"]) == envelope, "probe drift")
    for step, path in (("write", run.LOCK), ("evaluate", run.RAW)):
        check(read(run.OUT / (step + ".finished.json"))["sha256"] == digest(path), "receipt drift")
    locked, measured = read_lines(run.LOCK), read_lines(run.RAW)
    for records in (locked, measured):
        check([tuple(r["arm"]) for r in records] == run.plan.arms(cases), "arm order or coverage")
    return cases, locked, measured


def paired_rows(cases, locked, measured):
    old = {tuple(r["arm"]): r for r in read_lines(run.PREVIOUS / "development.jsonl")}
    rows = []
    drift = Counter()
    direct_drift = Counter()
    max_delta = 0.0
    for lock, item in zip(locked, measured, strict=True):
        arm = tuple(item["arm"])
        archive = old[arm]
        case = cases[arm[0]]
        _, targets = probes(case, DEV)
        check(lock["pre"] == item["pre"] == archive["pre"] and archive["targets"] == targets
              and lock["updates"] == archive["updates"] and lock["arm"] == item["arm"], "wrong input")
        check(list(lock["states"]) == list(run.METHODS) == list(lock["metrics"]), "incomplete write")
        for bank in BANKS:
            panel = item[bank]
            validate_output(panel["before"], targets)
            check(list(panel["points"]) == list(run.METHODS), "incomplete panel")
            for method, point in panel["points"].items():
                validate_output(point, targets, lock["states"][method])
        original_loss, changed, delta = compare_reference(item["dev"], archive, targets)
        drift.update(changed)
        max_delta = max(max_delta, delta)
        for method in run.METHODS:
            points = [item[k]["points"][method] for k in BANKS]
            direct_drift[method] += sum(points[0]["ids"][k] != points[1]["ids"][k] for k in "BC")
            for bank, point in zip(BANKS, points, strict=True):
                panel = item[bank]
                values = readout(panel["before"], panel["points"]["native"], point, targets, original_loss)
                rows.append(dict(case=arm[0], editor=arm[1], path=arm[2], relation=case["relation"],
                                 bank=bank, method=method, **values))
    audit = dict(arms=len(measured), states=len(locked) * len(run.METHODS),
                 reference_id_drift=dict(drift), max_reference_kl_difference=max_delta,
                 direct_id_drift_between_banks=dict(direct_drift))
    return rows, audit


def summarize(rows):
    counts, failures = {}, Counter()
    for key in rows[0]:
        if key in ("case", "editor", "path", "relation", "bank", "method"):
            continue
        if key == "failures":
            for row in rows:
                failures.update(row[key].split())
        elif key.endswith(("_kl", "_gap", "_margin")):
            counts["median_" + key] = median(r[key] for r in rows)
        else:
            counts[key] = sum(r[key] for r in rows)
    check(counts["cohort"] == sum(counts[k] for k in ("rescued", "persistent", "recovered_B_only",
                                                       "other_wrong")), "incomplete cohort")
    return dict(n=len(rows), **counts, failures=dict(failures))


def aggregate(rows):
    return {method: summarize([r for r in rows if r["method"] == method]) for method in run.METHODS}


def contrasts(rows):
    """Guard vs each control in exactly the same arm. Store gains and losses separately."""
    paired = {(r["case"], r["editor"], r["path"], r["method"]): r for r in rows}
    keys = [k[:-1] for k in paired if k[-1] == "guard"]
    check(len(paired) == len(rows) == len(keys) * len(run.METHODS), "duplicate or unpaired arms")
    result = {}
    for method in run.METHODS:
        if method == "guard":
            continue
        result[method] = {}
        for metric in ("joint", "C_direct", "B_para", "C_para", "passed"):
            diffs = [paired[k + ("guard",)][metric] - paired[k + (method,)][metric] for k in keys]
            result[method][metric] = [sum(v > 0 for v in diffs), diffs.count(0), sum(v < 0 for v in diffs)]
    return result


def verdict(dev, wording, drift):
    g = dev["guard"]
    direct = {"rescue": g["rescued"] > 0, "C_all": g["C_direct"] == g["n"],
              "no_new": g["new_intrusion"] == 0,
              **{"beat_" + k: g["joint"] > dev[k]["joint"] for k in ("native", "half", "decoy")}}
    fresh, ref = wording["guard"], wording["native"]
    transfer = {"reduced": fresh["B_para_lost_to_C"] < ref["B_para_lost_to_C"],
                "B_held": fresh["B_para"] >= ref["B_para"], "C_held": fresh["C_para"] >= ref["C_para"]}
    return dict(direct_checks=direct, direct=None if drift else all(direct.values()),
                wording_checks=transfer, wording=None if drift else all(transfer.values()))


def layer_stats(locks):
    stats = {}
    for method in run.METHODS:
        layers = [layer for row in locks for layer in row["metrics"][method].values()]
        check(len(layers) == 96, "layer coverage")
        stats[method] = {}
        for key in ("norm_ratio", "b_residual", "c_error"):
            values = [d[key] for d in layers]
            check(all(math.isfinite(x) and x >= 0 for x in values), "invalid residual")
            stats[method][key] = dict(min=min(values), median=median(values), max=max(values))
    return stats


def exploratory(rows, measured):
    """Post-run diagnostics only. None of these enter either frozen verdict."""
    group = [r for r in rows if r["bank"] == "wording"]
    guard = [r for r in group if r["method"] == "guard"]
    joint = [r for r in guard if r["joint"]]
    blockers = Counter(k for r in joint for k in r["failures"].split())
    relations = {}
    for rel in sorted({r["relation"] for r in group}):
        matched = [r for r in group if r["relation"] == rel]
        totals = aggregate(matched)
        relations[rel] = dict(joint={m: t["joint"] for m, t in totals.items()},
                              guard_vs_decoy=contrasts(matched)["decoy"]["joint"])
    misses, same_token = [], 0
    for row in measured:
        points = row["dev"]["points"]
        ref, now = points["native"], points["guard"]
        same = ref["ids"]["C"][0] == now["ids"]["C"][0]
        same_token += same
        if not now["prefix"]["C"]:
            misses.append(dict(arm=row["arm"], native=ref["text"]["C"], guard=now["text"]["C"],
                               same_first_id=same, target_margin=now["first"]["C"]["margin"]))
    return dict(C_first_same_as_native=same_token, C_misses=misses, by_relation=relations,
                guard_joint_failures_on_wording=dict(blockers),
                guard_joint_count_by_case=dict(Counter(r["case"] for r in joint)),
                guard_pass_count_by_case=dict(Counter(r["case"] for r in joint if r["passed"])))


def analyze():
    cases, locks, measured = verify_receipts()
    rows, audit = paired_rows(cases, locks, measured)
    result = dict(audit=audit, layers=layer_stats(locks))
    for bank in BANKS:
        group = [r for r in rows if r["bank"] == bank]
        totals = aggregate(group)
        check(totals["native"]["cohort"] == 28 and totals["native"]["n"] == 48, "original cohort drift")
        strata = {(r["editor"], r["path"]) for r in group}
        by_arm = {e + "_" + p: aggregate([r for r in group if (r["editor"], r["path"]) == (e, p)])
                  for e, p in sorted(strata)}
        result[bank] = dict(all=totals, guard_win_tie_loss=contrasts(group), by_editor_path=by_arm)
    result["verdict"] = verdict(result["dev"]["all"], result["wording"]["all"],
                                any(audit["reference_id_drift"].values()))
    result["exploratory"] = exploratory(rows, measured)
    return rows, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, result = analyze()
    args.out.mkdir(parents=True)
    save(args.out / "summary.json", result)
    with (args.out / "paired.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(result["audit"])
    print(result["verdict"])


if __name__ == "__main__":
    main()
