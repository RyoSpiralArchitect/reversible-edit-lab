"""Cross ROME key and value contexts on the pinned GPT-2 XL rollback panel."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import live_precision_chain as chain
from key_value_assay import evaluate_kv_forms
from key_value_editor import edit_kv
from live_precision_editor import LiveEditor
from live_scale_gpt2xl import verify_model
from run_xl_paraphrases import LAYER, comparisons, make_receipt

CONDITIONS = (
    ("canonical", "canonical"),
    ("crossed", "canonical"),
    ("canonical", "crossed"),
    ("crossed", "crossed"),
)
SOURCES = (
    "experiments/xl_key_value_plan.md", "experiments/novel_information_panel.json",
    "scripts/run_xl_key_value.py", "scripts/key_value_editor.py", "scripts/key_value_assay.py",
    "scripts/run_xl_paraphrases.py", "scripts/paraphrase_editor.py", "scripts/paraphrase_assay.py",
    "scripts/live_precision_chain.py", "scripts/live_precision_editor.py",
    "scripts/live_precision_assay.py", "scripts/live_scale_gpt2xl.py",
)


def assess(editor, cases):
    return {"original": chain.evaluate(editor.model, editor.tok, cases),
            "forms": evaluate_kv_forms(editor, cases)}


def run_condition(editor, cases, precision, key_arm, value_arm, baseline, original, out):
    arm = f"{key_arm}-{value_arm}"
    parameter = editor.model.get_parameter(LAYER)
    base_digest = baseline["original"]["state"]
    direct_states = {}
    next_states = {}
    rows = []
    for i, case in enumerate(cases):
        next_case = cases[(i + 1) % len(cases)]
        cid = case["case_id"]
        directory = out / arm / cid
        directory.mkdir(parents=True)
        row = {"case": cid, "next": next_case["case_id"], "precision": precision, "arm": arm,
               "key_arm": key_arm, "value_arm": value_arm}
        rows.append(row)
        started = time.monotonic()
        try:
            if chain.state_digest(editor.model) != base_digest:
                raise RuntimeError("Direct A did not start from the verified base")
            factors = edit_kv(editor, case, key_arm, value_arm, directory, "A")
            direct_states[cid] = assess(editor, cases)
            chain.save(directory / "A.json", direct_states[cid])
            if direct_states[cid]["original"]["state"] == base_digest:
                raise RuntimeError("Direct edit did not change state")
            path = out / "receipts" / f"{arm}-{cid}-receipt.npz"
            row["receipt"] = make_receipt(editor, path, original, parameter, factors, precision)
            chain.negative_checks(editor, parameter, path, precision)
            row["rejections"] = 2
            with torch.no_grad():
                parameter.copy_(chain.restore(editor, parameter, path, precision, True))
            restored = assess(editor, cases)
            chain.save(directory / "undo.json", restored)
            row["undo"] = comparisons(baseline, restored)
            if not all(row["undo"].values()):
                raise RuntimeError("Rollback differed from the unedited base")
            edit_kv(editor, next_case, key_arm, value_arm, directory, "next-B")
            next_states[cid] = assess(editor, cases)
            chain.save(directory / "next-B.json", next_states[cid])
        except Exception:
            row["error"] = traceback.format_exc()
        finally:
            row["seconds"] = time.monotonic() - started
            chain.save(directory / "row.json", row)
            with torch.no_grad():
                parameter.copy_(original)
        print(precision, arm, cid, round(row["seconds"], 1), row.get("error", "measured"), flush=True)

    for row in rows:
        cid = row["case"]
        if cid in next_states and row["next"] in direct_states:
            reference = direct_states[row["next"]]
            row["next_changed"] = reference["original"]["state"] != base_digest
            row["next_match"] = comparisons(reference, next_states[cid])
        chain.save(out / arm / cid / "row.json", row)
    chain.save(out / arm / "summary.json", rows)
    return all("error" not in row and row.get("next_changed") and
               all(row["next_match"].values()) for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("bfloat16", "float32"), required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out / args.precision
    out.mkdir(parents=True, exist_ok=False)
    (out / "work").mkdir()
    (out / "receipts").mkdir()

    torch.set_num_threads(1)
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    verify_model(args.workspace / "gpt2-xl", chain.file_hash)
    editor = LiveEditor(args.workspace / "gpt2-xl", ROOT / "work/upstream-memit-cpu",
                        args.workspace / "calibration", out / "work", "mps", args.precision)
    cases = json.loads((ROOT / "experiments/novel_information_panel.json").read_text())["cases"]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    chain.save(out / "run.json", dict(editor.metadata, source_commit=commit,
               sources={name: chain.file_hash(ROOT / name) for name in SOURCES}, platform=platform.platform(),
               mps_fallback=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0"),
               deterministic=True, threads=1, seed=7))
    baseline = assess(editor, cases)
    chain.save(out / "baseline.json", baseline)
    repeat = assess(editor, cases)
    chain.save(out / "no-edit.json", repeat)
    if not all(comparisons(baseline, repeat).values()):
        raise RuntimeError("No-edit repeat differed from baseline")

    original = editor.model.get_parameter(LAYER).detach().cpu().clone()
    complete = [run_condition(editor, cases, args.precision, key, value, baseline, original, out)
                for key, value in CONDITIONS]
    return 0 if all(complete) else 1


if __name__ == "__main__":
    raise SystemExit(main())
