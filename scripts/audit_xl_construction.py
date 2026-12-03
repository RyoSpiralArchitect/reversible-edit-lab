"""Audit the published common-batch GPT-2 XL measurements without running the model."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import report_xl_key_value as primary
import report_xl_paraphrases as prior
from report_live_precision import read, require, sha
from reversible_edit.roundoff import RoundoffPatch

FORMS = ("canonical", "code", "front", "far2")
PANEL = "experiments/novel_information_panel.json"
SOURCES = {"experiments/xl_key_value_batch_check.md", "scripts/check_xl_key_value_construction.py"}


def verify_manifest(directory, original, precision, tokenizer_path):
    data = read(directory / "manifest.json")
    run_path = original / "run.json"
    run = read(run_path)
    require(data["precision"] == precision and run["dtype"] == "torch." + precision and
            data["forms"] == list(FORMS), "precision or common batch forms")
    require(data["primary_run_sha256"] == sha(run_path) and
            data["primary_source_commit"] == run["source_commit"], "primary run binding")
    require(all(data[k] == run[k] for k in ("platform", "threads", "mps_fallback", "deterministic", "seed")),
            "common batch runtime")
    require(sha(tokenizer_path) == run["model_files"]["tokenizer.json"] ==
            primary.previous(f"{precision}/run.json")["model_files"]["tokenizer.json"], "tokenizer fingerprint")
    require(sha(ROOT / PANEL) == run["sources"][PANEL] ==
            primary.previous(f"{precision}/run.json")["sources"][PANEL], "case panel fingerprint")
    revision = data["source_commit"]
    require(re.fullmatch(r"[0-9a-f]{40}", revision) and set(data["sources"]) == SOURCES,
            "common batch source inventory")
    for name in SOURCES:
        committed = subprocess.check_output(["git", "show", f"{revision}:{name}"], cwd=ROOT)
        require(hashlib.sha256(committed).hexdigest() == data["sources"][name] == sha(ROOT / name),
                "common batch source " + name)


def compare_batch(measurement, split, recorded, cases, tok):
    """Require every planned common probe in case-major order; compare it to its scored primary row."""
    prior.require_sha(measurement["logits"])
    reference = {r["id"]: r for r in split["probes"]}
    plan = [(c, f) for c in cases for f in FORMS]
    observations = []
    expected = {}
    for row, (case, form) in zip(measurement["probes"], plan, strict=True):
        prior.check_form(row, tok, case, form, templates=primary.FORMS)
        old = reference[row["id"]]  # primary.read_assay checked the full split-batch order and scores
        scores = list(zip(row["forced"], old["forced"], strict=True))
        delta = {
            "split_whole_word": old["whole_word_match"],
            "whole_word_changed": row["whole_word_match"] != old["whole_word_match"],
            "generation_changed": row["generated_ids"] != old["generated_ids"],
            "first_rank_delta": row["first"]["rank"] - old["first"]["rank"],
            "forced_rank_deltas": [a["rank"] - b["rank"] for a, b in scores],
            "forced_logp_deltas": [a["logp"] - b["logp"] for a, b in scores],
            "target_logp_delta": row["target_logp"] - old["target_logp"],
        }
        expected[row["id"]] = delta
        observations.append(dict(delta, first_logp_delta=row["first"]["logp"] - old["first"]["logp"]))
    require(expected == recorded, "common/split per-probe differences")
    return observations


def own_contrasts(baseline, edited, cid):
    before, after = [{r["form"]: r for r in data["probes"] if r["case_id"] == cid}
                     for data in (baseline, edited)]
    gains = {f: after[f]["target_logp"] - before[f]["target_logp"] for f in FORMS}
    standard = gains["code"] - gains["canonical"]
    fronted = gains["far2"] - gains["front"]
    return {"hits": {f: after[f]["whole_word_match"] for f in FORMS}, "target_logp_gains": gains,
            "noun_standard": standard, "noun_fronted": fronted, "interaction": fronted - standard,
            "fronting_phrase": gains["front"] - gains["canonical"], "fronting_code": gains["far2"] - gains["code"]}


def summarize(differences):
    return {
        "rows": len(differences),
        "whole_word_changes": sum(x["whole_word_changed"] for x in differences),
        "generation_changes": sum(x["generation_changed"] for x in differences),
        "first_rank_changed_rows": sum(x["first_rank_delta"] != 0 for x in differences),
        "max_abs_first_rank_delta": max(abs(x["first_rank_delta"]) for x in differences),
        "max_abs_first_logp_delta": max(abs(x["first_logp_delta"]) for x in differences),
        "max_abs_forced_rank_delta": max(abs(d) for x in differences for d in x["forced_rank_deltas"]),
        "max_abs_forced_logp_delta": max(abs(d) for x in differences for d in x["forced_logp_deltas"]),
        "max_abs_target_logp_delta": max(abs(x["target_logp_delta"]) for x in differences),
    }


def bind_receipt(path, cell, record, precision):
    require(cell["receipt_sha256"] == record["sha256"] == sha(path) and record["bytes"] == path.stat().st_size,
            "primary receipt binding")
    with np.load(path, allow_pickle=False) as saved:
        require(cell["edited_layer_digest"] == record["edited"] == str(saved["edited_digest"].item()) and
                record["edited"] != record["target"], "edited layer binding")
        correction = RoundoffPatch.from_bytes(saved["patch"].tobytes())
        require(correction.exact and correction.precision == precision and
                correction.target_digest == record["target"] and correction.predicted_digest == record["predicted"] and
                correction.mismatch_count == record["mismatches"], "primary correction binding")


def audit_precision(run, precision, cases, tok, tokenizer_path):
    common = run / "construction_batch" / precision
    original = run / precision
    verify_manifest(common, original, precision, tokenizer_path)
    plan = [(arm, c["case_id"]) for arm in primary.ARMS for c in cases]
    files = {"manifest.json", "baseline.json", "summary.json"} | {f"{a}-{c}.json" for a, c in plan}
    require({p.name for p in common.glob("*.json")} == files, "incomplete or unexpected common batch files")

    base_path = original / "baseline.json"
    base = primary.read_assay(base_path, tok, cases)
    initial = base["original"]["state"]
    require(read(original / "no-edit.json") == base, "split no-edit repeat differs")
    common_base = read(common / "baseline.json")
    require(common_base["state"] == initial and common_base["primary_baseline_sha256"] == sha(base_path),
            "primary baseline binding")
    require(common_base["repeat_equal"] is True and
            common_base["repeat_logits"] == common_base["measurement"]["logits"], "common no-edit repeat differs")
    baseline_rows = compare_batch(common_base["measurement"], base["forms"], common_base["vs_split_batch"], cases, tok)

    summaries = []
    edited_rows = []
    hits = {arm: dict.fromkeys(FORMS, 0) for arm in primary.ARMS}
    for arm, cid in plan:
        name = f"{arm}-{cid}"
        cell = read(common / (name + ".json"))
        src = original / arm / cid
        row = read(src / "row.json")
        identity = {"arm": arm, "case": cid, "precision": precision}
        require(all(cell[k] == row[k] == v for k, v in identity.items()), "cell identity " + name)
        edited = primary.read_assay(src / "A.json", tok, cases)
        require(cell["primary_A_sha256"] == sha(src / "A.json") and
                cell["edited_state"] == edited["original"]["state"] != initial, "edited state binding " + name)
        require(cell["restored_state"] == read(src / "undo.json")["original"]["state"] == initial,
                "restored state binding " + name)
        bind_receipt(original / "receipts" / (name + "-receipt.npz"), cell, row["receipt"], precision)

        edited_rows.extend(compare_batch(cell["measurement"], edited["forms"], cell["vs_split_batch"], cases, tok))
        common_outcome = own_contrasts(common_base["measurement"], cell["measurement"], cid)
        split_outcome = own_contrasts(base["forms"], edited["forms"], cid)
        require(cell["own_common"] == common_outcome and cell["own_split"] == split_outcome, "own contrasts " + name)
        summaries.append(dict(identity, own_common=common_outcome, own_split=split_outcome))
        for form, hit in common_outcome["hits"].items():
            hits[arm][form] += hit
    require(read(common / "summary.json") == summaries, "common batch summary rows")
    return {"cells": len(summaries), "baseline": summarize(baseline_rows),
            "edited": summarize(edited_rows), "own_whole_word_hits": hits}


def audit(run, workspace):
    from tokenizers import Tokenizer
    path = workspace / "gpt2-xl/tokenizer.json"
    tok = Tokenizer.from_file(str(path))
    cases = read(ROOT / PANEL)["cases"]
    return {p: audit_precision(run, p, cases, tok, path) for p in prior.DTYPES}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Primary run containing construction_batch/")
    parser.add_argument("--workspace", type=Path, required=True, help="Prepared GPT-2 XL tokenizer workspace")
    args = parser.parse_args()
    print(json.dumps(audit(args.run, args.workspace), indent=2))
