"""Audit the complete two-precision pilot and derive its frozen continuation gates."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from novel_information import CONTROLS
from reversible_edit.roundoff import RoundoffPatch, apply_roundoff_patch, storage_bit_digest


def read(path):
    return json.loads(path.read_text())


def require(condition, label):
    if not condition:
        raise ValueError(label)


@lru_cache(maxsize=None)
def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bit_equal(left, right):
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()


def cast(array, precision):
    if precision == "float32":
        return array
    # Round IEEE binary32 to nearest BF16, ties to even, retaining FP32 containers.
    words = array.view("<u4")
    rounded = (words + 0x7fff + ((words >> 16) & 1)) & np.uint32(0xffff0000)
    return rounded.view("<f4")


def snapshot(path, layers=(4, 5, 6)):
    with path.open("rb") as handle:
        header_size = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_size))
    weights = {}
    for layer in layers:
        key = f"h.{layer}.mlp.c_proj.weight"
        info = header[key]
        require(info["dtype"] == "F32", key)
        weights["transformer." + key] = np.memmap(
            path, dtype="<f4", mode="r", shape=tuple(info["shape"]),
            offset=8 + header_size + info["data_offsets"][0])
    return weights


def phrase(ids, text, target_ids, target):
    boundary = re.escape(target) + r"(?=$|[\s.,!?;:\"')\]])"
    return ids[:len(target_ids)] == target_ids and re.match(boundary, text) is not None


def panel_spec(cases):
    rows = [(c["case_id"] + "/" + kind, kind, c[field].format(c["subject"]), c["target_new"]["str"])
            for c in cases for kind, field in (("rewrite", "prompt"), ("paraphrase", "paraphrase"))]
    rows.extend((f"control-{i}", "control", prompt, target)
                for i, (_, prompt, target) in enumerate(CONTROLS))
    return rows


def read_assay(path, spec, tokenizer):
    value = read(path)
    for key in ("state", "logits"):
        require(re.fullmatch("[0-9a-f]{64}", value[key]), str(path))
    for row, (name, kind, prompt, target) in zip(value["probes"], spec, strict=True):
        require([row[k] for k in ("id", "kind", "prompt", "target")] == [name, kind, prompt, target],
                f"{path} panel {name}")
        ids = row["generated_ids"]
        eos = tokenizer.token_to_id("<|endoftext|>")
        require(1 <= len(ids) <= 8 and eos not in ids[:-1] and (len(ids) == 8 or ids[-1] == eos),
                f"{path} invalid greedy sequence length")
        text = tokenizer.decode(ids, skip_special_tokens=False)
        target_ids = tokenizer.encode(target, add_special_tokens=False).ids
        require(text == row["generated"] and target_ids == row["target_ids"], f"{path} token mismatch")
        match = phrase(ids, text, target_ids, target)
        require(match == row["whole_word_match"] and
                (ids[:len(target_ids)] == target_ids) == row["target_prefix_match"], f"{path} scoring")
    return value


def compare(a, b):
    return {"state": a["state"] == b["state"], "logits": a["logits"] == b["logits"],
            "generations": all(x["generated_ids"] == y["generated_ids"]
                               for x, y in zip(a["probes"], b["probes"], strict=True))}


def quality(before, edited, case_id):
    old = {p["id"]: p for p in before["probes"]}
    new = {p["id"]: p for p in edited["probes"]}
    key = case_id + "/rewrite"
    current = new[key]
    controls = [k for k in old if old[k]["kind"] == "control"]
    known = [k for k in controls if old[k]["whole_word_match"]]
    lost = [k for k in known if not new[k]["whole_word_match"]]
    siblings = [k for k in old if old[k]["kind"] == "rewrite" and k != key]

    def leaked(probes):
        return [k for k in siblings if phrase(probes[k]["generated_ids"], probes[k]["generated"],
                                               current["target_ids"], current["target"])]

    leaks = leaked(new)
    return {"absent_before": not old[key]["whole_word_match"], "target": current["whole_word_match"],
            "paraphrase": new[case_id + "/paraphrase"]["whole_word_match"], "leaks": len(leaks),
            "leak_probes": leaks, "baseline_leak_probes": leaked(old), "sibling_probes": len(siblings),
            "baseline_correct": len(known), "controls_retained": len(known) - len(lost),
            "lost_control_probes": lost, "controls_total": len(controls),
            "identical_controls": sum(old[k]["generated_ids"] == new[k]["generated_ids"] for k in controls)}


def audit_layer(name, info, directory, precision, base):
    record = directory / (name + "-record.npz")
    fixture = directory / (name + "-fixture.npz")
    require(sha(record) == info["sha256"] and record.stat().st_size == info["bytes"]
            and sha(fixture) == info["fixture_sha256"], f"receipt/fixture hash {record}")
    with np.load(record, allow_pickle=False) as rec, np.load(fixture, allow_pickle=False) as saved:
        require(set(rec.files) == {"left", "right", "edited_digest", "patch"}, str(record))
        for field in ("left", "right", "patch"):
            require(bit_equal(rec[field], saved[field]), f"{record} {field}")
        original, edited, predicted = (saved[k] for k in ("original", "edited", "predicted"))
        require(bit_equal(original, cast(base, precision)), f"{record} base differs from pinned model")
        update = rec["left"] @ rec["right"].T
        require(bit_equal(cast(original + update, precision), edited), f"{record} FP32 factor write")
        require(bit_equal(cast(edited - update, precision), predicted), f"{record} FP32 subtraction")
        require(storage_bit_digest(edited, precision) == str(rec["edited_digest"].item()), str(record))
        patch = RoundoffPatch.from_bytes(rec["patch"].tobytes())
        require(patch.encoding == info["patch_encoding"] and patch.precision == precision, str(record))
        require(bit_equal(apply_roundoff_patch(predicted, patch), original), f"{record} correction")
        wrong_source = edited.copy()
        wrong_source.flat[0] = 1.0 if edited.flat[0] != 1.0 else 0.0
        require(storage_bit_digest(wrong_source, precision) != str(rec["edited_digest"].item()),
                f"{record} wrong-source digest accepted")
        wrong_prediction = predicted.copy()
        wrong_prediction.flat[0] = 1.0 if predicted.flat[0] != 1.0 else 0.0
        try:
            apply_roundoff_patch(wrong_prediction, patch)
        except ValueError as error:
            require("state digest" in str(error), f"{record} unexpected rejection: {error}")
        else:
            raise ValueError(f"{record} wrong prediction accepted")
        return bit_equal(predicted, original)


def source_checks(manifest, arm, paths):
    require(manifest["dtype"] == "torch." + arm.name and manifest["device"] == "mps", str(arm))
    require(manifest["torch_deterministic"] is True and manifest["threads"] == 1 and
            manifest["mps_fallback"] == "0", f"execution policy {arm}")
    for field, path in paths.items():
        require(sha(path) == manifest[field], f"{path} {field}")
    reference = read(paths["reference_manifest_sha256"])
    require(reference["hparams"] == manifest["hparams"] and reference["contexts"] == manifest["contexts"]
            and manifest["upstream_commit"] == reference["upstream_commit"], f"frozen editor {arm}")
    require(manifest["model_files"] == read(ROOT / "results/20261110_novel_information/run.json")["model_files"],
            f"pinned weights and tokenizer {arm}")
    require(manifest["author"]["base_files"] == reference["upstream_files"], f"author pin {arm}")
    cov_pins = read(paths["reference_manifest_sha256"].with_name("summary.json"))["binary_artifacts"]
    for name, expected in manifest["frozen_covariances"].items():
        require(expected == cov_pins[name], name)
    locations = [(manifest["model_files"], ROOT / "work/models/gpt2"),
                 (manifest["frozen_covariances"], paths["reference_manifest_sha256"].parent),
                 (manifest["author"]["base_files"], ROOT / "work/upstream-memit-cpu"),
                 (manifest["author"]["adapted_files"], arm / "work/author_live_precision")]
    for mapping, location in locations:
        for name, expected in mapping.items():
            require(sha(location / name) == expected, str(location / name))
    require(sha(arm / "author_live_precision.diff") == manifest["author"]["adaptation_diff_sha256"],
            f"adaptation diff {arm}")
    for name, expected in manifest["sources"].items():
        data = subprocess.check_output(["git", "show", manifest["commit"] + ":scripts/" + name], cwd=ROOT)
        require(hashlib.sha256(data).hexdigest() == expected, name)



def audit_cell(row, directory, source, base, cases, case_id, precision, algo, manifest, baseline, spec, tokenizer):
    states = {k: read_assay(directory / (k + ".json"), spec, tokenizer)
              for k in ("A", "checkpoint", "subtract", "exact", "direct-B", "following-B")}
    q = quality(baseline, states["A"], case_id)
    require(q == row["quality"] and (baseline["state"] != states["A"]["state"]) == row["changed"],
            f"{directory} quality/change")
    comparisons = {k: compare(baseline, states[k]) for k in ("checkpoint", "subtract", "exact")}
    comparisons["next_B"] = compare(states["direct-B"], states["following-B"])
    for method, checks in comparisons.items():
        require(all(checks.values()) == row[method], f"{directory} {method}")
    expected_names = {f"transformer.h.{j}.mlp.c_proj.weight"
                      for j in manifest["hparams"][algo]["layers"]}
    require(set(row["receipts"]) == expected_names, f"{directory} receipt inventory")
    subtraction = [audit_layer(n, rec, source, precision, base[n])
                   for n, rec in row["receipts"].items()]
    require(all(subtraction) == comparisons["subtract"]["state"], f"{directory} subtract state")
    require(row["negative_checks"] == 2 * len(expected_names), f"{directory} negative controls")
    cell = {"precision": precision, "algorithm": algo, "case": case_id, "next": row["B"],
            "quality": q, "comparisons": comparisons, "changed": row["changed"],
            "negative_checks": row["negative_checks"], "row_sha256": sha(directory/"row.json"),
            "record_bytes": sum(rec["bytes"] for rec in row["receipts"].values())}
    return cell


def summarize_arm(cells, precision, algo, repeat):
    sums = {k: sum(c["quality"][k] for c in cells) for k in
            ("absent_before", "target", "paraphrase", "leaks", "controls_retained", "baseline_correct")}
    gates = {"no_edit": all(repeat.values()), "changed": all(c["changed"] for c in cells),
             "exact_and_next": all(all(c["comparisons"][k].values()) for c in cells
                                   for k in ("checkpoint", "exact", "next_B")),
             "absent": sums["absent_before"] == 3, "rewrite": sums["target"] >= 2,
             "paraphrase": sums["paraphrase"] >= 1, "no_leaks": sums["leaks"] == 0,
             "retention": all(c["quality"]["controls_retained"] == c["quality"]["baseline_correct"] > 0
                              for c in cells)}
    return {"precision": precision, "algorithm": algo, **sums,
                           "gates": gates, "eligible": all(gates.values())}


def audit(run):
    paths = {"panel_sha256": ROOT / "experiments/novel_information_panel.json",
             "plan_sha256": ROOT / "experiments/live_precision_plan.md",
             "reference_manifest_sha256": ROOT / "results/20261110_factual_chain/run.json"}
    cases = read(paths["panel_sha256"])["cases"]
    spec = panel_spec(cases)
    model_dir = ROOT / "work/models/gpt2"
    base = snapshot(model_dir / "model.safetensors")
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    result = {"cells": [], "arms": [], "manifests": {}, "no_edit": {}, "receipts_checked": 0}
    for precision in ("float32", "bfloat16"):
        arm = run / precision
        manifest = read(arm / "run.json")
        source_checks(manifest, arm, paths)
        result["manifests"][precision] = {"commit": manifest["commit"],
                                         "sha256": sha(arm / "run.json")}
        baseline = read_assay(arm / "baseline.json", spec, tokenizer)
        repeat = compare(baseline, read_assay(arm / "no-edit.json", spec, tokenizer))
        result["no_edit"][precision] = repeat
        summary = read(arm / "summary.json")
        require(len(summary) == 6, f"{arm} incomplete")
        for alg_index, algo in enumerate(("rome", "memit")):
            cells = []
            for i, case in enumerate(cases):
                case_id = case["case_id"]
                directory = arm / (algo + "-" + case_id)
                row = read(directory / "row.json")
                require(row == summary[3 * alg_index + i] and row["complete"] and
                        [row["precision"], row["algorithm"], row["A"], row["B"]] ==
                        [precision, algo, case_id, cases[(i+1)%3]["case_id"]], str(directory))
                cell = audit_cell(row, directory, arm/"work"/directory.name, base, cases, case_id,
                                  precision, algo, manifest, baseline, spec, tokenizer)
                result["receipts_checked"] += len(row["receipts"])
                cells.append(cell)
            result["cells"].extend(cells)
            result["arms"].append(summarize_arm(cells, precision, algo, repeat))
    return result


def report(a):
    lines = ["# Live GPT-2 factual editing on Apple M4 GPU", "",
             "Each method/precision arm uses the same three assigned phrases, with 12 unrelated controls and two sibling rewrites per edit. Greedy phrase retrieval requires both a token prefix and a complete word boundary.", "",
             "| Precision | Editor | A absent before | A retrieved | Paraphrase | Sibling leaks | Retained baseline-correct controls | Failed gates |",
             "|---|---|---:|---:|---:|---:|---:|---|"]
    for arm in a["arms"]:
        failed = ", ".join(k for k, ok in arm["gates"].items() if not ok)
        lines.append("| {precision} | {algorithm} | {absent_before}/3 | {target}/3 | {paraphrase}/3 | "
                     "{leaks}/6 | {controls_retained}/{baseline_correct} | ".format(**arm) + (failed or "all passed") + " |")
    lines.extend(["", "| Comparison | Full state SHA matches | First-logit SHA matches | All 18 generations match |",
                  "|---|---:|---:|---:|"])
    for key, label in (("checkpoint", "Checkpoint vs baseline"), ("subtract", "Ordinary subtraction vs baseline"),
                       ("exact", "Exact correction vs baseline"), ("next_B", "B after exact undo vs direct B")):
        counts = [sum(c["comparisons"][key][k] for c in a["cells"]) for k in ("state", "logits", "generations")]
        lines.append("| " + label + " | " + " | ".join(f"{count}/12" for count in counts) + " |")
    lines.extend(["", f"The offline audit decoded every saved generated token sequence with the pinned tokenizer and replayed {a['receipts_checked']} layer records against the corresponding original safetensors weights. The audit recomputed both the stored write and subtract predictor from the serialized factors. Full-model and first-logit comparisons use the digests saved by the live forward pass. The frozen [plan](../../experiments/live_precision_plan.md) defines the thresholds. Each precision has three cases per editor. The repeated control questions measure retention within this panel.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, help="Defaults to the run directory.")
    args = parser.parse_args()
    audited = audit(args.run)
    out = args.output_dir or args.run
    out.mkdir(parents=True, exist_ok=True)
    for name, text in (("audit.json", json.dumps(audited, indent=2) + "\n"),
                       ("RESULTS.md", report(audited))):
        path = out / name
        if path.exists():
            require(path.read_text() == text, f"Existing output differs at {path}")
        else:
            path.write_text(text)
    print(report(audited))


if __name__ == "__main__":
    main()
