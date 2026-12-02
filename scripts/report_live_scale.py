"""Replay GPT-2 XL layer fixtures and score the six live ROME cells on CPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from tokenizers import Tokenizer
from report_live_precision import (audit_cell, compare, panel_spec, read, read_assay,
                                   require, sha, snapshot, summarize_arm)


REVISION = "15ea56dee5df4983c59b2538573817e1667135e2"
WEIGHTS_SHA256 = "0f8b28eb05a8075f48b61b6f35332978c74fc7763fa9fb4051a1c30511736a6a"


def git_object(repo, rev, name):
    return subprocess.check_output(["git", "show", rev + ":" + name], cwd=repo)


def calibration_inputs(workspace, run):
    reference = workspace / "calibration"
    files = ("run.json", "summary.json", "rome-authors.json", "memit-authors.json")
    for name in files:
        require(sha(reference / name) == sha(run / "calibration" / name), name)
    data = read(reference / "run.json")
    require(data["model_revision"] == REVISION and data["model_sha256"] == WEIGHTS_SHA256
            and data["model_files"]["model.safetensors"] == WEIGHTS_SHA256, "XL checkpoint pin")
    pilot = read(ROOT / "results/20261110_factual_chain/run.json")
    require(data["calibration"] == pilot["calibration"] and len(data["calibration"]) == 16 and
            data["contexts"] == pilot["contexts"] and data["upstream_commit"] == pilot["upstream_commit"]
            and data["upstream_files"] == pilot["upstream_files"], "frozen inputs")
    require(data["device"] == "cpu" and data["storage"] == "float32" and
            data["accumulation"] == "float64" and data["threads"] == 1, "calibration precision")
    for algo in ("rome", "memit"):
        filename = "hparams/" + algo.upper() + "/gpt2-xl.json"
        author = git_object(ROOT / "work/upstream-memit", data["upstream_commit"], filename)
        require(author == (reference / (algo + "-authors.json")).read_bytes(), filename)
        params = json.loads(author)
        params.update(mom2_n_samples=16, mom2_dataset="fixed_16_sentences", mom2_dtype="float64")
        if algo == "memit":
            params["layers"] = [17]
        require(data["hparams"][algo] == params, f"{algo} configuration")
    info = data["covariance"]["17"]
    require(info["shape"] == [6400, 6400] and info["tokens"] > 0
            and math.isfinite(info["ridge"]) and info["ridge"] > 0, "XL covariance metadata")
    covariances = read(reference / "summary.json")["binary_artifacts"]
    require(set(covariances) == {"work/covariance-17.npz"}, "XL covariance inventory")
    for name, expected in covariances.items():
        require(sha(reference/name) == expected, name)
    for name, expected in data["model_files"].items():
        require(sha(workspace/"gpt2-xl"/name) == expected, name)
    return data, covariances


def arm_inputs(run, workspace, name, precision, reference, covariance, panel):
    arm = run / name
    manifest = read(arm / "run.json")
    require(manifest["device"] == "mps" and manifest["dtype"] == "torch." + precision
            and manifest["algorithm"] == "rome" and manifest["precision"] == precision and
            manifest["threads"] == 1 and manifest["fallback"] == "0" and manifest["deterministic"] and
            manifest["seeds"] == [7], name + " execution")
    for field in ("model_files", "model_revision", "hparams", "contexts", "upstream_commit"):
        require(manifest[field] == reference[field], f"{name} {field}")
    expected = {"reference_manifest_sha256": workspace / "calibration/run.json",
                "panel_sha256": panel, "plan_sha256": ROOT / "experiments/live_scale_plan.md"}
    for key, path in expected.items():
        require(sha(path) == manifest[key], key)
    require(manifest["frozen_covariances"] == covariance, name + " covariance")
    author = manifest["author"]
    require(author["base_files"] == reference["upstream_files"] and
            sha(arm / "author_live_precision.diff") == author["adaptation_diff_sha256"], name + " adaptation")
    for mapping, directory in [(author["base_files"], ROOT / "work/upstream-memit-cpu"),
                               (author["adapted_files"], workspace/name/"author_live_precision")]:
        for file, expected_hash in mapping.items():
            require(sha(directory/file) == expected_hash, file)
    sources = dict(manifest["scripts"], **{"live_scale_gpt2xl.py": manifest["source_sha256"]})
    require(manifest["source_sha256"] == reference["script_sha256"], name + " calibration driver")
    for source, expected_hash in sources.items():
        content = git_object(ROOT, manifest["source_commit"], "scripts/" + source)
        require(hashlib.sha256(content).hexdigest() == expected_hash, source)
    return manifest


def audit(run, workspace):
    panel = ROOT / "experiments/novel_information_panel.json"
    cases = read(panel)["cases"]
    reference, covariance = calibration_inputs(workspace, run)
    spec = panel_spec(cases)
    weights = snapshot(workspace/"gpt2-xl/model.safetensors", layers=(17,))
    tokenizer = Tokenizer.from_file(str(workspace/"gpt2-xl/tokenizer.json"))
    result = {"revision": REVISION, "model_sha256": WEIGHTS_SHA256, "calibration": covariance,
              "cells": [], "arms": [], "no_edit": {}, "manifests": {}, "receipts_checked": 0,
              "incomplete": []}
    for precision in ("float32", "bfloat16"):
        name = "rome-" + precision
        arm = run / name
        manifest = arm_inputs(run, workspace, name, precision, reference, covariance, panel)
        result["manifests"][precision] = {"sha256": sha(arm/"run.json"), "commit": manifest["source_commit"]}
        baseline = read_assay(arm/"baseline.json", spec, tokenizer)
        repeat = compare(baseline, read_assay(arm/"no-edit.json", spec, tokenizer))
        result["no_edit"][precision] = repeat
        cells = []
        for i, (case, row) in enumerate(zip(cases, read(arm/"summary.json"), strict=True)):
            case_id = case["case_id"]
            directory = arm / case_id
            require(read(directory/"row.json") == row and row["A"] == case_id
                    and row["B"] == cases[(i+1)%3]["case_id"] and row["algorithm"] == "rome"
                    and row["precision"] == precision, str(directory))
            if "error" in row or row.get("complete") is not True or not row["exact"]:
                result["incomplete"].append({"precision": precision, "case": case_id,
                                             "detail": row["error"] if "error" in row else "Incomplete exact chain",
                                             "row_sha256": sha(directory/"row.json")})
                continue
            cell = audit_cell(row, directory, workspace/name/case_id, weights, cases, case_id,
                              precision, "rome", manifest, baseline, spec, tokenizer)
            for field in ("wall_seconds_including_evaluation_hashes_and_io", "process_peak_rss_bytes"):
                value = row[field]
                require(value > 0 and math.isfinite(value), str(directory) + " " + field)
                cell[field] = value
            cells.append(cell)
        result["cells"].extend(cells)
        result["receipts_checked"] += len(cells)
        if len(cells) == 3:
            result["arms"].append(summarize_arm(cells, precision, "rome", repeat))
    return result


def markdown(data):
    lines = ["# GPT-2 XL live ROME comparison", "",
             "The two precision arms use the same layer-17 ROME setup, calibration matrix and three cyclic case pairs. Each edit receives 18 greedy probes on Apple M4.",
             "", "| Precision | Initial absence | A rewrite | Paraphrase | Sibling leaks | Retained known controls | Failed gates |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for arm in data["arms"]:
        failed = ", ".join(key for key, passed in arm["gates"].items() if not passed)
        lines.append("| {precision} | {absent_before}/3 | {target}/3 | {paraphrase}/3 | "
                     "{leaks}/6 | {controls_retained}/{baseline_correct} | ".format(**arm)
                     + (failed or "all passed") + " |")
    lines.extend(["", "| Comparison | Full state SHA matches | First-logit SHA matches | All 18 generations match |",
                  "|---|---:|---:|---:|"])
    cells = data["cells"]
    for method in ("checkpoint", "subtract", "exact", "next_B"):
        values = [sum(c["comparisons"][method][key] for c in cells) for key in ("state", "logits", "generations")]
        lines.append(f"| {method} | " + " | ".join(f"{v}/{len(cells)}" for v in values) + " |")
    lines.extend(["", "| Precision | Median whole cell (s) | Max process RSS (GiB) | Median record (MiB) |",
                  "|---|---:|---:|---:|"])
    for arm in data["arms"]:
        subset = [c for c in cells if c["precision"] == arm["precision"]]
        elapsed = statistics.median(c["wall_seconds_including_evaluation_hashes_and_io"] for c in subset)
        peak = max(c["process_peak_rss_bytes"] for c in subset) / 2**30
        record = statistics.median(c["record_bytes"] for c in subset) / 2**20
        lines.append(f'| {arm["precision"]} | {elapsed:.1f} | {peak:.2f} | {record:.3f} |')
    lines.extend(["", f"The audit rederived {data['receipts_checked']} writes and their subtraction predictors from the pinned safetensors weights and the serialized factors. Every audited correction reproduced the original stored bits. Full-model and first-logit comparisons use recorded live-run digests. Whole-cell time includes editing, inference, state hashing and file I/O. Peak RSS is the cumulative per-process high water mark. The control denominator counts initially correct answers across three edits.", "",
                  "The [frozen scale plan](../../experiments/live_scale_plan.md) defines the six planned cells."])
    if data["incomplete"]:
        lines.append("")
        for row in data["incomplete"]:
            lines.append(f'Incomplete cell: {row["precision"]} {row["case"]}. See its saved row.json.')
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    data = audit(args.run, args.workspace)
    out = args.output_dir or args.run
    out.mkdir(parents=True, exist_ok=True)
    report = markdown(data)
    for name, value in (("audit.json", json.dumps(data, indent=2) + "\n"), ("RESULTS.md", report)):
        if (out/name).exists():
            require((out/name).read_text() == value, str(out/name))
        else:
            (out/name).write_text(value)
    print(report)


if __name__ == "__main__":
    main()
