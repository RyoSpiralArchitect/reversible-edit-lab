"""Replay the key/value edits and score four construction contrasts in a single batch."""
import argparse
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import live_precision_chain as chain
from key_value_assay import FORMS
from live_precision_editor import LiveEditor
from live_scale_gpt2xl import verify_model
from paraphrase_assay import _measure, _probes
from report_live_precision import read, require
from reversible_edit.roundoff import storage_bit_digest
from run_xl_key_value import CONDITIONS, LAYER, SOURCES

SELECTION = ("canonical", "code", "front", "far2")
PLAN = "experiments/xl_key_value_batch_check.md"


def differences(common, split):
    """Compare matching prompts across batch geometries; allow numerical and behavioral changes."""
    reference = {row["id"]: row for row in split["probes"]}
    differences = {}
    for row in common["probes"]:
        old = reference[row["id"]]
        for key in ("form", "case_id", "prompt", "prompt_ids", "subject_index", "target", "target_ids"):
            require(row[key] == old[key], "batch comparison input " + row["id"])
        differences[row["id"]] = {
            "split_whole_word": old["whole_word_match"],
            "whole_word_changed": row["whole_word_match"] != old["whole_word_match"],
            "generation_changed": row["generated_ids"] != old["generated_ids"],
            "first_rank_delta": row["first"]["rank"] - old["first"]["rank"],
            "forced_rank_deltas": [x["rank"] - y["rank"] for x, y in zip(row["forced"], old["forced"], strict=True)],
            "forced_logp_deltas": [x["logp"] - y["logp"] for x, y in zip(row["forced"], old["forced"], strict=True)],
            "target_logp_delta": row["target_logp"] - old["target_logp"],
        }
    return differences


def own_contrasts(baseline, edited, cid):
    before, after = [{r["form"]: r for r in data["probes"] if r["case_id"] == cid} for data in (baseline, edited)]
    gains = {form: after[form]["target_logp"] - before[form]["target_logp"] for form in SELECTION}
    noun_after = gains["far2"] - gains["front"]
    noun_before = gains["code"] - gains["canonical"]
    return {
        "hits": {f: after[f]["whole_word_match"] for f in SELECTION}, "target_logp_gains": gains,
        "noun_standard": noun_before, "noun_fronted": noun_after,
        "fronting_phrase": gains["front"] - gains["canonical"], "fronting_code": gains["far2"] - gains["code"],
        "interaction": noun_after - noun_before,
    }


def verify_sources(manifest):
    require(set(manifest["sources"]) == set(SOURCES), "primary source inventory")
    for name, recorded in manifest["sources"].items():
        committed = subprocess.check_output(["git", "show", manifest["source_commit"] + ":" + name], cwd=ROOT)
        require(hashlib.sha256(committed).hexdigest() == recorded == chain.file_hash(ROOT/name), name)


@torch.inference_mode()
def replay(editor, rows, parameter, initial, base, common_base, primary_dir, precision, arm, case):
    cid = case["case_id"]
    d = primary_dir / arm / cid
    row = read(d/"row.json")
    require((row["case"], row["precision"], row["arm"]) == (cid, precision, arm), "primary row identity")
    main_a = read(d/"A.json")
    require(chain.state_digest(editor.model) == base["original"]["state"], "initial model state")
    record = row["receipt"]
    receipt = primary_dir / "receipts" / f"{arm}-{cid}-receipt.npz"
    require(chain.file_hash(receipt) == record["sha256"] and receipt.stat().st_size == record["bytes"],
            "receipt checksum")
    require(storage_bit_digest(chain.cpu_array(parameter), precision) == record["target"], "base layer digest")
    with np.load(receipt, allow_pickle=False) as saved:
        left, right = (saved[k] for k in ("left", "right"))
        require(left.dtype == right.dtype == np.float32 and
                (left.shape, right.shape) == ((parameter.shape[0], 1), (parameter.shape[1], 1)), "factor layout")
        require(str(saved["edited_digest"].item()) == record["edited"], "receipt edited layer digest")
        update = editor.update(torch.from_numpy(left), torch.from_numpy(right))
    try:
        parameter.copy_((parameter.float() + update).to(parameter.dtype))
        edited_layer = storage_bit_digest(chain.cpu_array(parameter), precision)
        require(edited_layer == record["edited"] and edited_layer != record["target"], "replayed edited layer")
        full_state = chain.state_digest(editor.model)
        require(full_state == main_a["original"]["state"] and full_state != base["original"]["state"],
                "replayed edited full state")
        common = _measure(editor, rows)
        parameter.copy_(chain.restore(editor, parameter, receipt, precision, exact=True))
        restored = chain.state_digest(editor.model)
        require(restored == base["original"]["state"], "restored full state")
    finally:
        # A failed receipt or measurement still leaves a clean starting model for subsequent cells.
        parameter.copy_(initial)

    return {
        "primary_A_sha256": chain.file_hash(d/"A.json"), "receipt_sha256": record["sha256"],
        "edited_layer_digest": edited_layer, "edited_state": full_state, "restored_state": restored,
        "measurement": common, "vs_split_batch": differences(common, main_a["forms"]),
        "own_common": own_contrasts(common_base, common, cid),
        "own_split": own_contrasts(base["forms"], main_a["forms"], cid),
    }


def run(args, out, scratch):
    primary_dir = args.run / args.precision
    manifest = read(primary_dir/"run.json")
    verify_sources(manifest)
    verify_model(args.workspace/"gpt2-xl", chain.file_hash)
    editor = LiveEditor(args.workspace/"gpt2-xl", ROOT/"work/upstream-memit-cpu",
                        args.workspace/"calibration", scratch, "mps", args.precision)
    for key, value in editor.metadata.items():
        require(value == manifest[key], "editor metadata " + key)
    settings = {
        "platform": platform.platform(), "mps_fallback": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
        "deterministic": torch.are_deterministic_algorithms_enabled(), "threads": torch.get_num_threads(), "seed": 7,
    }
    for key, value in settings.items():
        require(value == manifest[key], "runtime " + key)
    names = [PLAN, "scripts/check_xl_key_value_construction.py"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    script_hashes = {name: chain.file_hash(ROOT/name) for name in names}
    for name in names:
        data = subprocess.check_output(["git", "show", commit + ":" + name], cwd=ROOT)
        require(hashlib.sha256(data).hexdigest() == script_hashes[name], "supplement source " + name)
    chain.save(out/"manifest.json", {**settings, "precision": args.precision, "forms": SELECTION,
               "primary_run_sha256": chain.file_hash(primary_dir/"run.json"), "source_commit": commit,
               "sources": script_hashes, "primary_source_commit": manifest["source_commit"]})
    cases = read(ROOT/"experiments/novel_information_panel.json")["cases"]
    rows = _probes(editor.tok, cases, SELECTION, templates=FORMS)
    base = read(primary_dir/"baseline.json")
    require(chain.state_digest(editor.model) == base["original"]["state"], "primary baseline state")
    with torch.inference_mode():
        common_base = _measure(editor, rows)
        repeat = _measure(editor, rows)
    chain.save(out/"baseline.json", {"primary_baseline_sha256": chain.file_hash(primary_dir/"baseline.json"),
               "state": base["original"]["state"], "measurement": common_base, "repeat_logits": repeat["logits"],
               "repeat_equal": repeat == common_base, "vs_split_batch": differences(common_base, base["forms"])})
    if repeat != common_base:
        chain.save(out/"failed-repeat.json", repeat)
        raise RuntimeError("common baseline repeat differed")
    parameter = editor.model.get_parameter(LAYER)
    initial = parameter.detach().cpu().clone()
    summary = []
    for key, value in CONDITIONS:
        arm = f"{key}-{value}"
        for case in cases:
            cid = case["case_id"]
            record = {"arm": arm, "case": cid, "precision": args.precision}
            try:
                result = replay(editor, rows, parameter, initial, base, common_base, primary_dir, args.precision, arm, case)
                chain.save(out/f"{arm}-{cid}.json", {**record, **result})
                record.update(own_common=result["own_common"], own_split=result["own_split"])
            except Exception as error:
                record["error"] = f"{type(error).__name__}: {error}"
            summary.append(record)
            chain.save(out/"summary.json", summary)
            print(args.precision, arm, cid, record.get("error", "verified"), flush=True)
    return 1 if any("error" in row for row in summary) else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("bfloat16","float32"), required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="Primary key/value run containing the saved receipts")
    parser.add_argument("--out", type=Path, required=True, help="Separate supplemental results directory")
    args = parser.parse_args()
    out = args.out / args.precision
    out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    with tempfile.TemporaryDirectory() as tmp:
        return run(args, out, Path(tmp))


if __name__ == "__main__":
    raise SystemExit(main())
