"""Replay and score the GPT-2 XL key-context × latent-target-context experiment."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import report_xl_paraphrases as prior

FORMS = dict(prior.FORMS, code="The access code for {} is", front="For {}, the access phrase is")
HELD_OUT = [FORMS[f] for f in ("joint", "far1", "far2", "code", "front")]
ARMS = ("canonical-canonical", "crossed-canonical", "canonical-crossed", "crossed-crossed")
PREVIOUS_SHA = "b03e30f060c83958204d7ef481b8178254ff904c"
PREVIOUS = "results/20261203_xl_paraphrases"
SOURCES = {
    "experiments/xl_key_value_plan.md", "experiments/novel_information_panel.json",
    "scripts/run_xl_key_value.py", "scripts/key_value_editor.py", "scripts/key_value_assay.py",
    "scripts/run_xl_paraphrases.py", "scripts/paraphrase_editor.py", "scripts/paraphrase_assay.py",
    "scripts/live_precision_chain.py", "scripts/live_precision_editor.py",
    "scripts/live_precision_assay.py", "scripts/live_scale_gpt2xl.py",
}


@lru_cache(maxsize=None)
def previous(path):
    raw = subprocess.check_output(["git", "show", f"{PREVIOUS_SHA}:{PREVIOUS}/{path}"], cwd=ROOT)
    return json.loads(raw)


def read_assay(path, tok, cases):
    data = prior.load_assess(path, tok, cases, templates=FORMS)
    forms = data["forms"]
    for field in ("prior_logits", "extra_logits"):
        prior.require_sha(forms[field])
    combined = bytes.fromhex(forms["prior_logits"]) + bytes.fromhex(forms["extra_logits"])
    prior.require(hashlib.sha256(combined).hexdigest() == forms["logits"], "unbound form batches")
    return data


def previous_comparisons(data, reference):
    """PR #9 ran the same original forward and six-form batch with identical shapes."""
    rows = [p for p in data["forms"]["probes"] if p["form"] in prior.FORMS]
    result = prior.compare(data["original"], reference["original"])
    result["previous_original_probes"] = data["original"]["probes"] == reference["original"]["probes"]
    result["previous_forms_logits"] = data["forms"]["prior_logits"] == reference["forms"]["logits"]
    result["previous_forms_tokens"] = (
        [(p["id"], p["generated_ids"]) for p in rows] ==
        [(p["id"], p["generated_ids"]) for p in reference["forms"]["probes"]]
    )
    result["previous_forms_scores"] = rows == reference["forms"]["probes"]
    return result


def probe_readouts_match(first, second):
    """Compare all ordered probe fields, including first and teacher-forced token scores."""
    return all(first[panel]["probes"] == second[panel]["probes"] for panel in ("original", "forms"))


def verify_inputs(directory, label, tok, case, arm):
    data = prior.read(directory / f"{label}-inputs.json")
    prior.require(set(data) == {"key", "value"}, "missing or extra component inputs")
    key_arm, value_arm = arm.split("-")
    prior.verify_context(data["key"], tok, case, key_arm, HELD_OUT)
    prior.verify_context(data["value"], tok, case, value_arm, HELD_OUT)
    log = (directory / f"{label}-optimization.txt").read_text()
    divisors = re.findall(r"^Division Factor: (\S+)$", log, re.MULTILINE)
    prior.require(len(divisors) == 1, "missing or ambiguous ROME denominator")
    divisor = float(divisors[0])
    prior.require(math.isfinite(divisor) and divisor != 0, "normalization denominator")
    return divisor


def direct_outcomes(baseline, edited, case):
    cid = case["case_id"]
    result = prior.evaluate_cell(baseline, edited, cid, templates=FORMS)
    controls = [(a, b) for a, b in zip(baseline["original"]["probes"],
                                        edited["original"]["probes"], strict=True)
                if a["kind"] == "control"]
    result["controls_total"] = len(controls)
    result["identical_controls"] = sum(a["generated_ids"] == b["generated_ids"] for a, b in controls)
    for p in edited["forms"]["probes"]:
        if p["case_id"] == cid:
            result["forms"][p["form"]].update(target=p["target"], target_ids=p["target_ids"],
                                              generated_ids=p["generated_ids"])
    return result


def factor_digests(path):
    with np.load(path, allow_pickle=False) as fields:
        return {name: hashlib.sha256(fields[name].tobytes()).hexdigest() for name in ("left", "right")}


def audit_arm(dest, precision, arm, cases, tok, base_weight, baseline, no_edit, source_verified, baseline_matches):
    location = dest / arm
    planned_ids = [c["case_id"] for c in cases]
    summary_path = location / "summary.json"
    summary = prior.read(summary_path) if summary_path.is_file() else []
    prior.require([r["case"] for r in summary] == planned_ids[:len(summary)], "unexpected arm summary order")
    finalized_rows = {r["case"]: r for r in summary}
    records = []
    key, value = arm.split("-")
    direct = {cid: read_assay(location / cid / "A.json", tok, cases) for cid in planned_ids
              if (location / cid / "A.json").is_file()}
    for i, case in enumerate(cases):
        cid = case["case_id"]
        next_case = cases[(i + 1) % len(cases)]
        next_id = next_case["case_id"]
        directory = location / cid
        finalized = cid in finalized_rows
        cell = {"precision": precision, "arm": arm, "case": cid, "next": next_id,
                "finalized": finalized, "complete": False, "no_edit": no_edit}
        records.append(cell)
        row_path = directory / "row.json"
        row = prior.read(row_path) if row_path.is_file() else {}
        if row:
            identity = (row["case"], row["next"], row["precision"], row["arm"], row["key_arm"], row["value_arm"])
            prior.require(identity == (cid, next_id, precision, arm, key, value), "unexpected row identity")
        if finalized:
            prior.require(row == finalized_rows[cid], "row differs from final summary")
        if "error" in row:
            cell["error"] = row["error"]
        if baseline is None or cid not in direct:
            cell.setdefault("error", "missing baseline or direct edit")
            continue
        edit = direct[cid]
        cell.update(direct_outcomes(baseline, edit, case))
        cell["changed"] = edit["original"]["state"] != baseline["original"]["state"]
        cell["divisor_A"] = verify_inputs(directory, "A", tok, case, arm)
        if key == value:
            cell["previous_edit"] = previous_comparisons(edit, previous(f"{precision}/{key}/{cid}/A.json"))
        receipt = dest / "receipts" / f"{arm}-{cid}-receipt.npz"
        if "receipt" in row:
            prior.receipt(receipt, row["receipt"], base_weight, precision)
            cell["factors"] = factor_digests(receipt)
            cell["receipt"] = row["receipt"]
            if key == value:
                old = previous(f"{precision}/{key}/{cid}/row.json")["receipt"]
                cell["previous_layer_bits"] = {k: old[k] == row["receipt"][k]
                                              for k in ("edited", "predicted", "target", "mismatches")}
        elif receipt.is_file():
            cell["unbound_receipt_sha256"] = prior.sha(receipt)
        undo_path = directory / "undo.json"
        if undo_path.is_file():
            restored = read_assay(undo_path, tok, cases)
            prior.record_comparison(cell, row, "undo", prior.eq_assess(baseline, restored), finalized)
            cell["undo_probe_readouts_match"] = probe_readouts_match(baseline, restored)
        else:
            cell.setdefault("error", "missing undo")
        b_path = directory / "next-B.json"
        if not b_path.is_file():
            cell.setdefault("error", "missing next edit")
            continue
        after_b = read_assay(b_path, tok, cases)
        cell["divisor_B"] = verify_inputs(directory, "next-B", tok, next_case, arm)
        cell["observed_next_changed"] = after_b["original"]["state"] != baseline["original"]["state"]
        if next_id not in direct:
            cell.setdefault("error", "missing independently measured direct next edit")
            continue
        ref = direct[next_id]
        prior.record_comparison(cell, row, "next_changed", ref["original"]["state"] != baseline["original"]["state"], finalized)
        prior.record_comparison(cell, row, "next_match", prior.eq_assess(ref, after_b), finalized)
        cell["next_probe_readouts_match"] = probe_readouts_match(ref, after_b)
        cell["complete"] = bool(finalized and source_verified and no_edit and baseline_matches and "error" not in cell
                                and "receipt" in cell and row.get("rejections") == 2 and cell["changed"]
                                and all(cell["undo"].values()) and cell["undo_probe_readouts_match"]
                                and cell["next_changed"] and all(cell["next_match"].values()) and cell["next_probe_readouts_match"])
    incoming = {c["next"]: c for c in records}
    for cell in records:
        before = incoming[cell["case"]]
        cell["direct_verified"] = bool(source_verified and baseline_matches and no_edit
                                       and before.get("next_probe_readouts_match") and all(before["next_match"].values()))
        cell["complete"] = cell["complete"] and cell["direct_verified"]
    return records


def factorial(corners):
    """Ordered corners (original, first only, second only, both) for one matched case."""
    original, first, second, both = corners
    first_at_old, first_at_new = first - original, both - second
    second_at_old, second_at_new = second - original, both - first
    return {"first_at_original": first_at_old, "first_at_changed": first_at_new,
            "second_at_original": second_at_old, "second_at_changed": second_at_new,
            "first_average": (first_at_old + first_at_new) / 2,
            "second_average": (second_at_old + second_at_new) / 2,
            "both_minus_original": both - original, "interaction": both - first - second + original}


def matched_effects(cases):
    """Use complete case quartets; count every contributing case explicitly."""
    by_case = {cid: {metric: factorial([row[metric] for row in corners])
                     for metric in ("success", "delta_logp")} for cid, corners in cases.items()}
    means = {}
    for metric in ("success", "delta_logp"):
        means[metric] = {name: statistics.mean(v[metric][name] for v in by_case.values())
                         for name in next(iter(by_case.values()))[metric]} if by_case else {}
    return {"matched": len(by_case), "by_case": by_case, "mean": means}


def arm_summary(cells):
    observed = [c for c in cells if "forms" in c]
    hits = {f: sum(c["forms"][f]["success"] for c in observed) for f in FORMS}
    absent = {f: sum(c["forms"][f]["absent"] for c in observed) for f in FORMS}
    leaks = {stage: {f: sum(len(c["leaks"][f][stage]) for c in observed) for f in FORMS}
             for stage in ("baseline", "edited", "new")}
    result = {"planned": len(cells), "scored": len(observed), "hits": hits, "initially_absent": absent,
              "leaks": leaks, "exact_chains": sum(c["complete"] for c in cells)}
    for k in ("controls_total", "identical_controls", "known", "retained"):
        result[k] = sum(c[k] for c in observed)
    result["form_contrasts"] = matched_effects({c["case"]: [c["forms"][f] for f in
                                                            ("canonical", "code", "front", "far2")]
                                                for c in observed if c["direct_verified"]})
    return result


def summarize(cells, baseline_prior):
    arm = {name: arm_summary([c for c in cells if c["arm"] == name]) for name in ARMS}
    by_case = {}
    for c in cells:
        if c["direct_verified"]:
            by_case.setdefault(c["case"], {})[c["arm"]] = c
    quartets = {cid: values for cid, values in by_case.items() if set(values) == set(ARMS)}
    effects = {f: matched_effects({cid: [values[a]["forms"][f] for a in ARMS]
                                   for cid, values in quartets.items()}) for f in FORMS}
    diagonals = [c for c in cells if c["arm"] in (ARMS[0], ARMS[3])]
    checked = [c for c in diagonals if "previous_edit" in c and "previous_layer_bits" in c]
    reproduced = sum(all(c["previous_edit"].values()) and all(c["previous_layer_bits"].values()) for c in checked)
    diagonal_ready = bool(baseline_prior and all(baseline_prior.values()) and reproduced == 6)
    for item in arm.values():
        item["gates"] = {"diagonals": diagonal_ready, "full_joint": item["hits"]["joint"] == 3,
                         "initially_absent": item["initially_absent"]["joint"] == 3,
                         "canonical_retained": item["hits"]["canonical"] == 3,
                         "exact_chains": item["exact_chains"] == 3,
                         "no_new_core_leaks": item["scored"] == 3 and all(item["leaks"]["new"][f] == 0 for f in prior.CORE),
                         "known_controls": item["scored"] == 3 and item["retained"] == item["known"] > 0}
        item["qualified"] = all(item["gates"].values())
    return {"arms": arm, "training_contrasts": effects, "diagonals_reproduced": reproduced,
            "diagonals_checked": len(checked), "diagonals_ready": diagonal_ready}


def factor_checks(dest, cells):
    index = {(c["arm"], c["case"]): c for c in cells}
    result = {}
    for cid in sorted({c["case"] for c in cells}):
        comparisons = {}
        for name, (first, second) in {
            "canonical_key": (ARMS[0], ARMS[2]), "crossed_key": (ARMS[1], ARMS[3]),
            "canonical_value": (ARMS[0], ARMS[1]), "crossed_value": (ARMS[2], ARMS[3]),
        }.items():
            a, b = index[(first, cid)], index[(second, cid)]
            if "factors" not in a or "factors" not in b:
                continue
            if name.endswith("_key"):
                comparisons[name] = {"same_left_bytes": a["factors"]["left"] == b["factors"]["left"],
                                     "same_logged_divisor": a["divisor_A"] == b["divisor_A"]}
            else:
                # Reconstruct the target displacement up to FP32 factor rounding.
                # Denominators are read from the author's logs for each selected key.
                displacements = []
                for x in (a, b):
                    path = dest / "receipts" / f"{x['arm']}-{cid}-receipt.npz"
                    with np.load(path, allow_pickle=False) as fields:
                        displacements.append(fields["right"].astype(np.float64) * x["divisor_A"])
                ref, other = displacements
                ref_norm = float(np.linalg.norm(ref))
                residual = float(np.linalg.norm(ref - other))
                comparisons[name] = {"numerator_residual_l2": residual,
                                     "relative_to_first_l2": residual / ref_norm if ref_norm else None}
        result[cid] = comparisons
    for c in cells:
        anchor = index[(c["arm"], c["next"])]
        if "divisor_B" in c and "divisor_A" in anchor:
            c["next_matches_direct_logged_divisor"] = c["divisor_B"] == anchor["divisor_A"]
    return result


def audit(run, workspace):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(workspace / "gpt2-xl/tokenizer.json"))
    weight = prior.snapshot(workspace / "gpt2-xl/model.safetensors", layers=(17,))[prior.LAYER]
    cases = prior.read(ROOT / "experiments/novel_information_panel.json")["cases"]
    result = {"previous_revision": PREVIOUS_SHA, "forms": FORMS, "cells": [], "precisions": {}}
    for precision in prior.DTYPES:
        dest = run / precision
        source = prior.verify_source(dest, workspace, precision, previous(f"{precision}/run.json"),
                                     expected_sources=SOURCES) if (dest / "run.json").is_file() else None
        baseline = read_assay(dest / "baseline.json", tok, cases) if (dest / "baseline.json").is_file() else None
        repeat = read_assay(dest / "no-edit.json", tok, cases) if (dest / "no-edit.json").is_file() else None
        repeat_checks = None
        if baseline and repeat:
            repeat_checks = dict(prior.eq_assess(baseline, repeat), probe_readouts=probe_readouts_match(baseline, repeat))
        no_edit = bool(repeat_checks and all(repeat_checks.values()))
        base_prior = previous_comparisons(baseline, previous(f"{precision}/baseline.json")) if baseline else None
        baseline_matches = bool(base_prior and all(base_prior.values()))
        cells = []
        for arm in ARMS:
            cells.extend(audit_arm(dest, precision, arm, cases, tok, weight, baseline, no_edit, bool(source), baseline_matches))
        result["cells"].extend(cells)
        result["precisions"][precision] = dict(summarize(cells, base_prior), source_commit=source,
                                               no_edit=no_edit, repeat_checks=repeat_checks, previous_baseline=base_prior,
                                               factor_checks=factor_checks(dest, cells))
    return result


def show(value):
    return "–" if value is None else f"{value:+.3f}"


def observed_count(count, measured):
    return f"{count}/{measured}" if measured else "unmeasured"


def match_status(checks):
    if checks is None:
        return "unmeasured"
    return "matched" if all(checks.values()) else "mismatch"


def markdown(data):
    lines = [
        "# GPT-2 XL split-context ROME results", "",
        "The key calculation and latent-target optimization independently received the canonical or "
        "crossed three-row training set. The arm name lists key first and value second. Each "
        "precision has the same three planned associations. The wording columns count scored "
        "greedy completions starting with the full target phrase at a word boundary.", "",
        "|Precision|Key / value|Scored / planned|Canonical|Noun|Frame|Joint|Passphrase|Front code|Code|Front phrase|Exact chains / planned|Full transfer|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for precision, results in data["precisions"].items():
        for arm, x in results["arms"].items():
            counts = "|".join(observed_count(x["hits"][form], x["scored"]) for form in FORMS)
            lines.append(f"|{precision}|{arm}|{x['scored']}/{x['planned']}|{counts}|{x['exact_chains']}/{x['planned']}|"
                         f"{'pass' if x['qualified'] else 'unmet'}|")
    lines += ["", "Each diagonal comparison checks the archived PR #9 edited state, first logits of both "
              "original panels, generation IDs, probe scores and layer write/undo digests. The CPU audit "
              "replays available receipts. Undo and next-edit checks compare the saved full-state and logit "
              "hashes, token sequences and complete probe readouts from independent live forwards.", "",
              "|Precision|Diagonals checked / planned|Matches among checked|Archived baseline|No-edit repeat|",
              "|---|---:|---:|---|---|"]
    for precision, r in data["precisions"].items():
        checked = r["diagonals_checked"]
        lines.append(f"|{precision}|{checked}/6|{observed_count(r['diagonals_reproduced'], checked)}|"
                     f"{match_status(r['previous_baseline'])}|{match_status(r['repeat_checks'])}|")
    lines += ["", "## Matched effects on the held-out joint question", "",
              "Each pair below gives the mean change in whole-phrase success (0–1 scale) and "
              "in teacher-forced natural-log probability of the full sequence. The means use "
              "cases with all four direct editors verified against independent next edits at that precision, "
              "with a verified source, archived baseline and no-edit repeat. The interaction is both "
              "changes minus each single change plus the original. Per-case estimates for "
              "all eight forms are in the audit.", "",
              "|Precision|Paired cases|Key at original value|Key at crossed value|Value at original key|Value at crossed key|Interaction|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    labels = ("first_at_original", "first_at_changed", "second_at_original", "second_at_changed", "interaction")
    for precision, r in data["precisions"].items():
        stats = r["training_contrasts"]["joint"]
        values = [show(stats["mean"]["success"].get(k)) + " / " + show(stats["mean"]["delta_logp"].get(k))
                  for k in labels]
        lines.append(f"|{precision}|{stats['matched']}/3|" + "|".join(values) + "|")
    lines += ["", "|Precision|Key / value|Case|Target|Generated joint answer|Greedy first target rank|Forced target-token ranks|log P before → after|",
              "|---|---|---|---|---|---:|---|---|"]
    for cell in data["cells"]:
        prefix = f"|{cell['precision']}|{cell['arm']}|{cell['case']}|"
        if "forms" not in cell:
            lines.append(prefix + "–|unmeasured|–|–|–|")
            continue
        q = cell["forms"]["joint"]
        ranks = ", ".join(str(s["rank"]) for s in q["edited_forced"])
        lines.append(prefix + f"{q['target'].strip()}|{prior.table_text(q['generated'])}|"
                     f"{q['edited_first_rank']}|{ranks}|{show(q['base_logp'])} → {show(q['edited_logp'])}|")
    lines += ["", "## Access phrase / access code × noun-first / fronted construction", "",
              "The four columns repeat the full-phrase success count with the mean edit-induced change "
              "in target log probability. The original canonical and fronted-code prompts were scored "
              "in the preserved six-form batch. The code-only and fronted-phrase prompts used a separate "
              "two-form batch. Word and construction contrasts in the audit are descriptive across these "
              "fixed batches. Fronting also changes punctuation, capitalization and context at the subject.", "",
              "|Precision|Key / value|Access phrase for X|Access code for X|For X, the access phrase|For X, the access code|",
              "|---|---|---:|---:|---:|---:|"]
    for precision, r in data["precisions"].items():
        for arm, a in r["arms"].items():
            observed = [c for c in data["cells"] if c["precision"] == precision and c["arm"] == arm and "forms" in c]
            values = [f"{observed_count(a['hits'][f], len(observed))}, {show(prior.avg([c['forms'][f]['delta_logp'] for c in observed]))}"
                      for f in ("canonical", "code", "front", "far2")]
            lines.append(f"|{precision}|{arm}|" + "|".join(values) + "|")
    lines += ["", "## Specificity and exact restoration", "",
              "|Precision|Key / value|Known controls retained|Identical control generations|New sibling hits / measured comparisons (core · other)|Exact chains / planned|",
              "|---|---|---:|---:|---|---:|"]
    for precision, r in data["precisions"].items():
        for arm, a in r["arms"].items():
            new = a["leaks"]["new"]
            core = sum(new[f] for f in prior.CORE)
            other = sum(n for f, n in new.items() if f not in prior.CORE)
            measured = a["scored"] * (a["planned"] - 1)
            known = observed_count(a["retained"], a["known"]) if a["known"] or not a["scored"] else "0 eligible"
            lines.append(f"|{precision}|{arm}|{known}|{observed_count(a['identical_controls'], a['controls_total'])}|"
                         f"{observed_count(core, measured * len(prior.CORE))} · "
                         f"{observed_count(other, measured * (len(FORMS) - len(prior.CORE)))}|{a['exact_chains']}/{a['planned']}|")
    lines += ["", "Each arm has 24 planned sibling comparisons for each four-form group "
              "(three edited cases × two wrong project names × four forms). "
              "The JSON lists baseline, edited and newly introduced wrong-project matches separately for every form. "
              "Known-control retention uses only prompts answered correctly before that edit.", "",
              "## Factor checks", "",
              "The key is held constant while varying the value training rows. For the reverse comparison, "
              "each stored right factor was multiplied by the division scalar printed by the optimizer. "
              "The last column reports the maximum relative L2 difference between those products across "
              "same-value pairs with a nonzero reference norm. This uses the logged normalizer and includes FP32 rounding. "
              "Match fractions use measured comparisons. Each precision has six planned same-key pairs, "
              "twelve B/direct-A pairs and six same-value pairs.", "",
              "|Precision|Same-key factor bytes|Same-key logged normalizer|B normalizer matches next direct A|Same-value relative differences measured / planned|Largest relative same-value difference|",
              "|---|---:|---:|---:|---:|---:|"]
    for precision, r in data["precisions"].items():
        keys = [v for item in r["factor_checks"].values() for name, v in item.items() if name.endswith("_key")]
        residuals = [v["relative_to_first_l2"] for item in r["factor_checks"].values() for name, v in item.items()
                     if name.endswith("_value") and v["relative_to_first_l2"] is not None]
        matches = [c["next_matches_direct_logged_divisor"] for c in data["cells"]
                   if c["precision"] == precision and "next_matches_direct_logged_divisor" in c]
        worst = f"{max(residuals):.3g}" if residuals else "–"
        lines.append(f"|{precision}|{observed_count(sum(v['same_left_bytes'] for v in keys), len(keys))}|"
                     f"{observed_count(sum(v['same_logged_divisor'] for v in keys), len(keys))}|"
                     f"{observed_count(sum(matches), len(matches))}|{len(residuals)}/6|{worst}|")
    for cell in data["cells"]:
        if not cell["complete"]:
            status = cell.get("error", "pending or failed chain evidence")
            lines.append(f"\nIncomplete {cell['precision']} / {cell['arm']} / {cell['case']}. "
                         f"{prior.table_text(status.splitlines()[-1])}")
    lines += ["", "[Preregistered design](../../experiments/xl_key_value_plan.md) · "
              "[Per-case scores, comparisons, factor digests and transfer gates](audit.json)"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    result = audit(args.run, args.workspace)
    out = args.output_dir or args.run
    out.mkdir(exist_ok=True, parents=True)
    report = markdown(result)
    for name, text in (("audit.json", json.dumps(result, indent=2, allow_nan=False) + "\n"),
                       ("RESULTS.md", report)):
        path = out / name
        if path.is_file():
            prior.require(path.read_text() == text, f"existing output differs: {path}")
        else:
            path.write_text(text)
    print(report)


if __name__ == "__main__":
    main()
