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
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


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



METHODS = (
    ("checkpoint", "Checkpoint vs baseline"),
    ("subtract", "Ordinary subtraction vs baseline"),
    ("exact", "Exact correction vs baseline"),
    ("next_B_pair", "Following B vs direct B (pair only)"),
    ("direct_B_anchor", "Direct B vs independent cyclic A"),
    ("next_B", "Changed B matching direct B and independent cyclic A"),
)
METRICS = ("state", "logits", "generations")


def checked_next_edit(baseline, direct, following, anchor):
    """Distinguish equality of a pair from agreement with an actual independent edit."""
    pair = compare(direct, following) if direct is not None and following is not None else None
    reference = compare(direct, anchor) if direct is not None and anchor is not None else None
    changed = None if direct is None else direct["state"] != baseline["state"]
    validated = None
    if pair is not None and reference is not None:
        validated = {k: changed and pair[k] and reference[k] for k in METRICS}
    return changed, pair, reference, validated


def audit_cell(row, directory, source, base, case_id, next_id, next_directory, precision, algo,
               manifest, baseline, spec, tokenizer):
    def assay(path):
        return read_assay(path, spec, tokenizer) if path.exists() else None

    states = {k: assay(directory / (k + ".json"))
              for k in ("A", "checkpoint", "subtract", "exact", "direct-B", "following-B")}
    anchor = assay(next_directory / "A.json")
    finished = row.get("complete") is True and "error" not in row
    q = quality(baseline, states["A"], case_id) if states["A"] is not None else None
    changed = states["A"]["state"] != baseline["state"] if q is not None else None
    if finished or "quality" in row or "changed" in row:
        require(q is not None and q == row["quality"] and changed == row["changed"],
                f"{directory} quality/change")
    comparisons = {}
    for method in ("checkpoint", "subtract", "exact"):
        current = states[method]
        checks = compare(baseline, current) if current is not None else None
        if finished or method in row:
            require(checks is not None and all(checks.values()) == row[method], f"{directory} {method}")
        comparisons[method] = checks

    b_changed, pair, reference, validated = checked_next_edit(
        baseline, states["direct-B"], states["following-B"], anchor)
    if finished or "next_B" in row:
        require(states["direct-B"] is not None, f"{directory} missing direct B")
        if pair is None:
            require(row.get("exact") is False and row["next_B"] is False,
                    f"{directory} missing following B after exact undo")
        else:
            require(row.get("exact") is True and all(pair.values()) == row["next_B"],
                    f"{directory} raw next B")
    comparisons.update(next_B_pair=pair, direct_B_anchor=reference, next_B=validated)
    b_quality = quality(baseline, states["following-B"], next_id) if pair is not None else None
    expected = {f"transformer.h.{j}.mlp.c_proj.weight" for j in manifest["hparams"][algo]["layers"]}
    receipts = row.get("receipts", {})
    require(receipts.keys() <= expected, f"{directory} unknown layer")
    if finished:
        require(receipts.keys() == expected and row["negative_checks"] == 2 * len(expected),
                f"{directory} receipt inventory / negative controls")
    subtraction = [audit_layer(n, rec, source, precision, base[n]) for n, rec in receipts.items()]
    if receipts.keys() == expected and comparisons["subtract"] is not None:
        require(all(subtraction) == comparisons["subtract"]["state"], f"{directory} subtract state")
    return {"precision": precision, "algorithm": algo, "case": case_id, "next": next_id,
            "quality": q, "following_B_quality": b_quality, "direct_B_changed": b_changed,
            "comparisons": comparisons, "changed": changed, "finished": finished,
            "error": row.get("error"), "negative_checks": row.get("negative_checks"),
            "row_sha256": sha(directory/"row.json") if (directory/"row.json").exists() else None,
            "receipts_checked": len(receipts), "record_bytes": sum(i["bytes"] for i in receipts.values())}


def load_rows(arm, directories):
    """A killed process can leave row files ahead of the arm's final summary."""
    summary_path = arm / "summary.json"
    summary = read(summary_path) if summary_path.exists() else []
    require(len(summary) <= len(directories), f"{arm} unexpected extra rows")
    rows = []
    for i, directory in enumerate(directories):
        path = directory / "row.json"
        row = read(path) if path.exists() else None
        if i < len(summary):
            require(summary[i] == row, f"{path} conflicts with summary")
        rows.append(row)
    return rows, len(summary)


def audit_arm(directories, raw_rows, sources, base, cases, precision, algo, manifest,
              baseline, repeat, spec, tokenizer):
    cells = []
    for i, (case, directory, row, source) in enumerate(zip(cases, directories, raw_rows, sources, strict=True)):
        case_id = case["case_id"]
        j = (i + 1) % len(cases)
        next_id = cases[j]["case_id"]
        if row is not None:
            require([row["precision"], row["algorithm"], row["A"], row["B"]] ==
                    [precision, algo, case_id, next_id], f"{directory} case identity")
        cell = audit_cell(row or {"error": "No row was written"}, directory, source, base, case_id,
                          next_id, directories[j], precision, algo, manifest, baseline, spec, tokenizer)
        cells.append(cell)
    return cells, summarize_arm(cells, precision, algo, repeat)


def summarize_arm(cells, precision, algo, repeat):
    qualities = [c["quality"] for c in cells if c["quality"] is not None]
    sums = {k: sum(q[k] for q in qualities) for k in
            ("absent_before", "target", "paraphrase", "leaks", "controls_retained", "baseline_correct")}
    measurements = [c[k] for c in cells for k in ("quality", "following_B_quality")]
    gates = {"complete": len(cells) == 3 and all(c["finished"] for c in cells),
             "no_edit": all(repeat.values()), "changed": all(c["changed"] is True for c in cells),
             "exact_and_next": all(c["comparisons"][k] is not None and all(c["comparisons"][k].values())
                                   for c in cells for k in ("checkpoint", "exact", "next_B")),
             "absent": sums["absent_before"] == 3, "rewrite": sums["target"] >= 2,
             "paraphrase": sums["paraphrase"] >= 1, "no_leaks": len(qualities) == 3 and sums["leaks"] == 0,
             "retention": all(q is not None and q["controls_retained"] == q["baseline_correct"] > 0
                              for q in measurements)}
    return {"precision": precision, "algorithm": algo, **sums, "planned": len(cells),
            "quality_measured": len(qualities), "gates": gates, "eligible": all(gates.values())}


def comparison_table(cells):
    lines = ["", "Each entry gives matches / mismatches / unmeasured out of "
             f"{len(cells)} planned cells. The validated B comparison also requires a changed state "
             "and agreement with the separately optimized A for that same request.", "",
             "| Comparison | Full model state | First logits | All 18 generations |", "|---|---:|---:|---:|"]
    for method, label in METHODS:
        measured = [c["comparisons"][method] for c in cells if c["comparisons"][method] is not None]
        counts = []
        for key in METRICS:
            matches = sum(v[key] for v in measured)
            counts.append(f"{matches} / {len(measured)-matches} / {len(cells)-len(measured)}")
        lines.append("| " + label + " | " + " | ".join(counts) + " |")
    return lines


def incomplete_notes(cells):
    return [f'- {c["precision"]} {c["algorithm"]} {c["case"]}: '
            + (c["error"].strip().splitlines()[-1] if c["error"] else "Exact undo or next B failed or was unmeasured.")
            for c in cells if not c["finished"] or c["comparisons"]["next_B"] is None
            or not all(c["comparisons"]["next_B"].values())]


def audit(run):
    from tokenizers import Tokenizer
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
        dirs = [arm / (algo + "-" + c["case_id"]) for algo in ("rome", "memit") for c in cases]
        rows, _ = load_rows(arm, dirs)
        for offset, algo in enumerate(("rome", "memit")):
            indices = slice(offset * len(cases), (offset + 1) * len(cases))
            directories = dirs[indices]
            sources = [arm / "work" / d.name for d in directories]
            cells, scores = audit_arm(directories, rows[indices], sources, base, cases, precision,
                                      algo, manifest, baseline, repeat, spec, tokenizer)
            result["cells"].extend(cells)
            result["arms"].append(scores)
            result["receipts_checked"] += sum(c["receipts_checked"] for c in cells)
    return result


def report(a):
    lines = ["# Live GPT-2 factual editing on Apple M4 GPU", "",
             "Each method/precision arm uses the same three assigned phrases, with 12 unrelated controls and two sibling rewrites per edit. Greedy phrase retrieval requires both a token prefix and a complete word boundary.", "",
             "| Precision | Editor | A measured | A absent before | A retrieved | Paraphrase | Sibling leaks | Retained baseline-correct controls | Failed gates |",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for arm in a["arms"]:
        failed = ", ".join(k for k, ok in arm["gates"].items() if not ok)
        lines.append("| {precision} | {algorithm} | {quality_measured}/{planned} | {absent_before}/3 | {target}/3 | {paraphrase}/3 | "
                     "{leaks}/6 | {controls_retained}/{baseline_correct} | ".format(**arm) + (failed or "all passed") + " |")
    lines.extend(comparison_table(a["cells"]))
    lines.extend(incomplete_notes(a["cells"]))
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
