"""Measure word choice, linking construction, transfer and exact rollback on GPT-2 XL."""
import argparse
import contextlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import live_precision_chain as chain
from live_precision_editor import LiveEditor
from live_scale_gpt2xl import verify_model
from paraphrase_assay import FORMS, evaluate_forms, diagnose
from paraphrase_editor import configure
from reversible_edit.roundoff import make_roundoff_patch, storage_bit_digest

LAYER = "transformer.h.17.mlp.c_proj.weight"
ARMS = ("canonical", "crossed")


def assessment(editor, cases):
    return {"original": chain.evaluate(editor.model, editor.tok, cases),
            "forms": evaluate_forms(editor, cases)}


def comparisons(ref, actual):
    return {"state": ref["original"]["state"] == actual["original"]["state"],
            **{group + "_logits": ref[group]["logits"] == actual[group]["logits"]
               for group in ("original", "forms")},
            **{group + "_tokens": [(p["id"], p["generated_ids"]) for p in ref[group]["probes"]]
               == [(p["id"], p["generated_ids"]) for p in actual[group]["probes"]]
               for group in ("original", "forms")}}


def make_receipt(editor, path, initial, edited, pair, precision):
    left, right = pair
    pred = chain.cpu_array(chain.prediction(editor, edited, left, right))
    patch = make_roundoff_patch(chain.cpu_array(initial), pred, precision, strategy="xor_zstd", level=3)
    source = storage_bit_digest(chain.cpu_array(edited), precision)
    np.savez(path, edited_digest=np.array(source), left=left.numpy(), right=right.numpy(),
             patch=np.frombuffer(patch.to_bytes(), dtype=np.uint8))
    return {"bytes": path.stat().st_size, "sha256": chain.file_hash(path), "predicted": patch.predicted_digest,
            "target": patch.target_digest, "edited": source, "mismatches": patch.mismatch_count}


def run_arm(editor, cases, precision, arm, base, initial, out, work):
    param = editor.model.get_parameter(LAYER)
    rows, direct, after_b = [], {}, {}

    def edit(case, label, directory):
        settings = configure(editor, case, arm, held_out_templates=[FORMS[k] for k in ("joint", "far1", "far2")])
        chain.save(directory / (label + "-inputs.json"), settings)
        with (directory / (label + "-optimization.txt")).open("x") as log, contextlib.redirect_stdout(log):
            return editor.edit("rome", case)[LAYER]

    for index, case in enumerate(cases):
        next_case = cases[(index + 1) % len(cases)]
        cid = case["case_id"]
        folder = out / arm / cid
        folder.mkdir(parents=True)
        row = {"case": cid, "next": next_case["case_id"], "precision": precision, "arm": arm}
        rows.append(row)
        start = time.perf_counter()
        try:
            if chain.state_digest(editor.model) != base["original"]["state"]:
                raise RuntimeError("Direct edit did not start at baseline")
            pair = edit(case, "A", folder)
            direct[cid] = assessment(editor, cases)
            chain.save(folder/"A.json", direct[cid])
            if direct[cid]["original"]["state"] == base["original"]["state"]:
                raise RuntimeError("No-op edit")
            path = work / f"{arm}-{cid}-receipt.npz"
            row["receipt"] = make_receipt(editor, path, initial, param, pair, precision)
            chain.negative_checks(editor, param, path, precision)
            row["rejections"] = 2
            chain.save(folder/"intervention.json", diagnose(editor, case, *pair))
            if chain.state_digest(editor.model) != direct[cid]["original"]["state"]:
                raise RuntimeError("Diagnostic changed model state")
            with torch.no_grad():
                param.copy_(chain.restore(editor, param, path, precision, True))
            undone = assessment(editor, cases)
            chain.save(folder/"undo.json", undone)
            row["undo"] = comparisons(base, undone)
            if not all(row["undo"].values()):
                raise RuntimeError("Exact undo did not match baseline")
            edit(next_case, "next-B", folder)
            after_b[cid] = assessment(editor, cases)
            chain.save(folder/"next-B.json", after_b[cid])
        except Exception:
            row["error"] = traceback.format_exc()
        finally:
            row["seconds"] = time.perf_counter() - start
            chain.save(folder/"row.json", row)
            # Reset only after the B result or retained failure; direct A trials
            # are independent of the previous chain.
            with torch.no_grad():
                param.copy_(initial)
        print(precision,arm,cid,round(row["seconds"],1),row.get("error","measured"),flush=True)
    for row in rows:
        if row["case"] in after_b and row["next"] in direct:
            ref = direct[row["next"]]
            row["next_changed"] = ref["original"]["state"] != base["original"]["state"]
            row["next_match"] = comparisons(ref, after_b[row["case"]])
        chain.save(out/arm/row["case"]/"row.json", row)
    chain.save(out/arm/"summary.json", rows)
    return all("error" not in row and row.get("next_changed") and all(row["next_match"].values()) for row in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True, help="Pinned XL model and verified layer calibration")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--precision", choices=["bfloat16","float32"], required=True)
    args = parser.parse_args()
    out = args.out / args.precision
    out.mkdir(exist_ok=False, parents=True)
    work = out / "work"
    work.mkdir()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    verify_model(args.workspace/"gpt2-xl", chain.file_hash)
    editor = LiveEditor(args.workspace/"gpt2-xl", ROOT/"work/upstream-memit-cpu", args.workspace/"calibration",
                        work, "mps", args.precision)
    panel = ROOT/"experiments/novel_information_panel.json"
    cases = json.loads(panel.read_text())["cases"]
    files = [ROOT/f for f in ("experiments/xl_paraphrase_plan.md","experiments/novel_information_panel.json",
        "scripts/run_xl_paraphrases.py","scripts/paraphrase_assay.py","scripts/paraphrase_editor.py",
        "scripts/live_precision_chain.py","scripts/live_precision_editor.py","scripts/live_precision_assay.py")]
    chain.save(out/"run.json", dict(editor.metadata, source_commit=subprocess.check_output(
        ["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(), platform=platform.platform(),
        sources={str(p.relative_to(ROOT)):chain.file_hash(p) for p in files},
        mps_fallback=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK","0"), deterministic=True, threads=1, seed=7))
    base = assessment(editor, cases)
    chain.save(out/"baseline.json", base)
    repeat = assessment(editor, cases)
    chain.save(out/"no-edit.json", repeat)
    if not all(comparisons(base, repeat).values()):
        raise RuntimeError("No-edit repeat differs")
    initial = editor.model.get_parameter(LAYER).detach().cpu().clone()
    complete = [run_arm(editor, cases, args.precision, arm, base, initial, out, work) for arm in ARMS]
    return 0 if all(complete) else 1


if __name__ == "__main__":
    raise SystemExit(main())
