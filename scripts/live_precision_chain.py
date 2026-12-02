"""Run a frozen A -> undo -> B trial against a direct B on the same GPU."""
import argparse
import contextlib
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from live_precision_assay import evaluate, quality, same, state_digest
from live_precision_editor import LiveEditor
from reversible_edit.roundoff import RoundoffPatch, apply_roundoff_patch, make_roundoff_patch, storage_bit_digest


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cpu_array(tensor):
    return tensor.detach().float().cpu().numpy().copy()


def prediction(editor, edited, left, right):
    return (edited.float() - editor.update(left, right)).to(edited.dtype)


def make_record(editor, path, fixture, original, edited, factors, precision):
    left, right = factors
    pred = cpu_array(prediction(editor, edited, left, right))
    original_array, edited_array = cpu_array(original), cpu_array(edited)
    patch = make_roundoff_patch(original_array, pred, precision, strategy="xor_zstd", level=3)
    source = storage_bit_digest(edited_array, precision)
    patch_bytes = np.frombuffer(patch.to_bytes(), dtype=np.uint8)
    np.savez(path, edited_digest=np.array(source), left=left.numpy(), right=right.numpy(), patch=patch_bytes)
    # Independent replay fixture, never passed to restore().
    np.savez(fixture, original=original_array, edited=edited_array, predicted=pred,
             left=left.numpy(), right=right.numpy(), patch=patch_bytes)
    return {"bytes": path.stat().st_size, "sha256": file_hash(path),
            "fixture_sha256": file_hash(fixture), "patch_encoding": patch.encoding}


def restore(editor, edited, path, precision, exact):
    with np.load(path, allow_pickle=False) as fields:
        if storage_bit_digest(cpu_array(edited), precision) != str(fields["edited_digest"].item()):
            raise ValueError("edited state mismatch")
        left, right = [torch.from_numpy(fields[k]) for k in ("left", "right")]
        pred = prediction(editor, edited, left, right)
        if not exact:
            return pred
        patch = RoundoffPatch.from_bytes(fields["patch"].tobytes())
        corrected = apply_roundoff_patch(cpu_array(pred), patch)
        return torch.from_numpy(corrected).to(edited.device, edited.dtype)


def negative_checks(editor, edited, path, precision):
    wrong = edited.detach().clone()
    wrong.flatten()[0] = 1.0 if wrong.flatten()[0].item() != 1.0 else 0.0
    try:
        restore(editor, wrong, path, precision, True)
    except ValueError as error:
        if str(error) != "edited state mismatch":
            raise
    else:
        raise RuntimeError("Wrong edited state was accepted")
    with np.load(path, allow_pickle=False) as fields:
        pred = cpu_array(prediction(editor, edited, *(torch.from_numpy(fields[k]) for k in ("left", "right"))))
        pred.flat[0] = 1.0 if pred.flat[0] != 1.0 else 0.0
        patch = RoundoffPatch.from_bytes(fields["patch"].tobytes())
    try:
        apply_roundoff_patch(pred, patch)
    except ValueError as error:
        if "state digest" not in str(error):
            raise
    else:
        raise RuntimeError("Wrong predictor was accepted")


@torch.no_grad()
def copy_weights(params, values):
    for name, value in values.items():
        params[name].copy_(value)


def run_cell(editor, cases, index, algorithm, precision, baseline, original, directory, work):
    case = cases[index]
    following = cases[(index + 1) % len(cases)]
    params = dict(editor.model.named_parameters())
    row = {"algorithm": algorithm, "precision": precision, "A": case["case_id"], "B": following["case_id"]}
    directory.mkdir()
    work.mkdir()
    def edit(label, request):
        with (directory / (label + ".txt")).open("x") as stream, contextlib.redirect_stdout(stream):
            return editor.edit(algorithm, request)
    def measure(label):
        current = evaluate(editor.model, editor.tok, cases)
        save(directory / (label + ".json"), current)
        return current
    def require_base():
        if state_digest(editor.model) != baseline["state"]:
            raise RuntimeError("Source is not the original model")
    try:
        require_base()
        edit("direct-B-optimizer", following)
        direct_b = measure("direct-B")
        copy_weights(params, original)
        require_base()
        factors = edit("A-optimizer", case)
        after = measure("A")
        row["quality"] = quality(baseline, after, case, cases)
        row["changed"] = after["state"] != baseline["state"]
        edited = {name: params[name].detach().clone() for name in factors}
        records = {}
        row["receipts"] = {}
        for name, pair in factors.items():
            records[name] = work / (name + "-record.npz")
            row["receipts"][name] = make_record(editor, records[name], work / (name + "-fixture.npz"),
                                                original[name], edited[name], pair, precision)
            negative_checks(editor, edited[name], records[name], precision)
        row["negative_checks"] = 2 * len(factors)
        for method in ("checkpoint", "subtract", "exact"):
            copy_weights(params, edited)
            if state_digest(editor.model) != after["state"]:
                raise RuntimeError("Undo arm start mismatch")
            for name in reversed(list(factors)):
                new = (original[name] if method == "checkpoint" else
                       restore(editor, params[name], records[name], precision, method == "exact"))
                copy_weights(params, {name: new})
            result = measure(method)
            row[method] = same(baseline, result)
        if row["exact"]:
            edit("following-B-optimizer", following)
            row["next_B"] = same(direct_b, measure("following-B"))
        else:
            row["next_B"] = False
        row["complete"] = True
    except Exception:
        row["error"] = traceback.format_exc()
    finally:
        save(directory / "row.json", row)
        copy_weights(params, original)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--precision", choices=["float32", "bfloat16"], required=True)
    parser.add_argument("--device", choices=["mps", "cuda"], default="mps")
    args = parser.parse_args()
    out = args.out / args.precision
    out.mkdir(parents=True, exist_ok=False)
    work = out / "work"
    work.mkdir()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    panel = ROOT / "experiments/novel_information_panel.json"
    cases = json.loads(panel.read_text())["cases"]
    editor = LiveEditor(ROOT / "work/models/gpt2", ROOT / "work/upstream-memit-cpu",
                        ROOT / "results/20261110_factual_chain", work, args.device, args.precision)
    save(out / "run.json", dict(editor.metadata, platform=platform.platform(), panel_sha256=file_hash(panel),
        sources={p.name: file_hash(p) for p in sorted((ROOT/"scripts").glob("live_precision_*.py"))},
        commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        plan_sha256=file_hash(ROOT/"experiments/live_precision_plan.md"),
        torch_deterministic=torch.are_deterministic_algorithms_enabled(),
        threads=torch.get_num_threads(), mps_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0")))
    shutil.copyfile(work/"author_live_precision.diff", out/"author_live_precision.diff")
    baseline = evaluate(editor.model, editor.tok, cases)
    repeat = evaluate(editor.model, editor.tok, cases)
    save(out / "baseline.json", baseline)
    save(out / "no-edit.json", repeat)
    if not same(baseline, repeat):
        raise RuntimeError("No-edit repeat mismatch")
    rows = []
    for algorithm in ("rome", "memit"):
        hp = editor.hparams[algorithm]
        original = {hp.rewrite_module_tmp.format(layer)+".weight":
                    editor.model.get_parameter(hp.rewrite_module_tmp.format(layer)+".weight").detach().cpu().clone()
                    for layer in hp.layers}
        for i, case in enumerate(cases):
            label = algorithm + "-" + case["case_id"]
            start = time.perf_counter()
            row = run_cell(editor, cases, i, algorithm, args.precision, baseline, original, out/label, work/label)
            rows.append(row)
            print(label, "exact", row.get("exact"), "next", row.get("next_B"), row.get("error",""),
                  round(time.perf_counter()-start,1), flush=True)
    save(out/"summary.json", rows)
    return 0 if all(row.get("complete") for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
