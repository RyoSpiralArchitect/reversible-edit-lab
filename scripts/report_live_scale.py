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
from report_live_precision import (audit_arm, compare, comparison_table, incomplete_notes, load_rows, panel_spec, read, read_assay,
                                   require, sha, snapshot)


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


WALL_SECONDS = "wall_seconds_including_evaluation_hashes_and_io"
PEAK_RSS = "process_peak_rss_bytes"


def audit_scale_arm(arm, scratch, weights, cases, precision, manifest, baseline, repeat, spec, tokenizer):
    directories = [arm / c["case_id"] for c in cases]
    rows, finalized = load_rows(arm, directories)
    sources = [scratch / d.name for d in directories]
    cells, scores = audit_arm(directories, rows, sources, weights, cases, precision, "rome",
                              manifest, baseline, repeat, spec, tokenizer)
    for i, (cell, row) in enumerate(zip(cells, rows, strict=True)):
        row = row or {}
        # run_cell writes its numerical evidence before the outer runner saves both costs.
        expect_costs = i < finalized or WALL_SECONDS in row or PEAK_RSS in row
        for field in (WALL_SECONDS, PEAK_RSS):
            value = row.get(field)
            if expect_costs:
                require(type(value) in (int, float) and value > 0 and math.isfinite(value),
                        f"{cell['case']} {field}")
            cell[field] = value
    return cells, scores


def audit(run, workspace):
    from tokenizers import Tokenizer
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
        cells, scores = audit_scale_arm(arm, workspace/name, weights, cases, precision, manifest,
                                        baseline, repeat, spec, tokenizer)
        result["receipts_checked"] += sum(c["receipts_checked"] for c in cells)
        result["cells"].extend(cells)
        result["arms"].append(scores)
    result["incomplete"] = incomplete_notes(result["cells"])
    return result


def markdown(data):
    lines = ["# GPT-2 XL live ROME comparison", "",
             "The two precision arms use the same layer-17 ROME setup, calibration matrix and three cyclic case pairs. Each edit receives 18 greedy probes on Apple M4.",
             "", "| Precision | A measured | Initial absence | A rewrite | Paraphrase | Sibling leaks | Retained known controls | Failed gates |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for arm in data["arms"]:
        failed = ", ".join(key for key, passed in arm["gates"].items() if not passed)
        lines.append("| {precision} | {quality_measured}/{planned} | {absent_before}/3 | {target}/3 | {paraphrase}/3 | "
                     "{leaks}/6 | {controls_retained}/{baseline_correct} | ".format(**arm)
                     + (failed or "all passed") + " |")
    cells = data["cells"]
    lines.extend(comparison_table(cells))
    lines.extend(["", "| Precision | Timed completed cells / planned | Median whole cell (s) | Max process RSS (GiB) | Median record (MiB) |",
                  "|---|---:|---:|---:|---:|"])
    for arm in data["arms"]:
        subset = [c for c in cells if c["precision"] == arm["precision"] and c["finished"]]
        timed = [c for c in subset if c[WALL_SECONDS] is not None]
        elapsed = f"{statistics.median(c[WALL_SECONDS] for c in timed):.1f}" if timed else "unmeasured"
        peak = f"{max(c[PEAK_RSS] for c in timed) / 2**30:.2f}" if timed else "unmeasured"
        record = f"{statistics.median(c['record_bytes'] for c in subset) / 2**20:.3f}" if subset else "unmeasured"
        lines.append(f'| {arm["precision"]} | {len(timed)}/{arm["planned"]} | {elapsed} | {peak} | {record} |')
    lines.extend(["", f"The audit rederived {data['receipts_checked']} writes and their subtraction predictors from the pinned safetensors weights and the serialized factors. Every audited correction reproduced the original stored bits. Full-model and first-logit comparisons use recorded live-run digests. Whole-cell time includes editing, inference, state hashing and file I/O. Peak RSS is the cumulative per-process high water mark. The control denominator counts initially correct answers across three edits.", "",
                  "The [frozen scale plan](../../experiments/live_scale_plan.md) defines the six planned cells."])
    lines.extend(data["incomplete"])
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
