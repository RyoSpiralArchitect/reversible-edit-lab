"""Conditional, same-panel GPT-2 XL replication. Run stages in separate processes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, GPT2LMHeadModel

MODEL = "openai-community/gpt2-xl"
REV = "15ea56dee5df4983c59b2538573817e1667135e2"
SHA = "0f8b28eb05a8075f48b61b6f35332978c74fc7763fa9fb4051a1c30511736a6a"
MODEL_SIZE = 6431829964
FILES = ["config.json", "merges.txt", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json"]


GIT_BLOBS = {
    "config.json": "932bdee9f4b3878f7f285187564b46f256243aff",
    "merges.txt": "226b0752cac7789c48f0cb3ec53eda48b7be36cc",
    "tokenizer.json": "4b988bccc9dc5adacd403c00b4704976196548f8",
    "tokenizer_config.json": "be4d21d94f3b4687e5a54d84bf6ab46ed0f8defd",
    "vocab.json": "1f1d9aaca301414e7f6c9396df506798ff4eb9a6",
}


def verify_model(model_dir, file_hash):
    weights = model_dir / "model.safetensors"
    if weights.stat().st_size != MODEL_SIZE or file_hash(weights) != SHA:
        raise ValueError("Unexpected GPT-2 XL tensor file")
    for name, expected in GIT_BLOBS.items():
        data = (model_dir / name).read_bytes()
        header = f"blob {len(data)}".encode() + b"\0"
        if hashlib.sha1(header + data).hexdigest() != expected:
            raise ValueError(f"Unexpected GPT-2 XL configuration/tokenizer file: {name}")


def ensure_space(path, needed):
    available = shutil.disk_usage(path).free
    if available < needed:
        raise OSError(f"Need {needed} open bytes under {path}, have {available}")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["download", "calibrate", "run"])
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--algorithm", choices=["rome"], default="rome")
    parser.add_argument("--precision", choices=["float32", "bfloat16"])
    parser.add_argument("--device", choices=["mps", "cuda"], default="mps")
    return parser.parse_args()


def calibrate(repo, model_dir, output, source, file_hash, save):
    if output.exists():
        raise FileExistsError(output)
    verify_model(model_dir, file_hash)
    ensure_space(output.parent, 6400 * 6400 * 8 + (1 << 20))
    output.mkdir(parents=True)
    work = output / "work"
    work.mkdir()
    ref = json.loads((repo / "results/20261110_factual_chain/run.json").read_text())
    hparams = {}
    for name in ["rome", "memit"]:
        rel = f"hparams/{name.upper()}/gpt2-xl.json"
        raw = subprocess.check_output(["git", "-C", str(source), "show", f'{ref["upstream_commit"]}:{rel}'])
        (output / (name + "-authors.json")).write_bytes(raw)
        hp = json.loads(raw)
        hp.update(mom2_n_samples=len(ref["calibration"]), mom2_dataset="fixed_16_sentences", mom2_dtype="float64")
        hparams[name] = hp
    # The shared editor initializes covariance by the MEMIT layer list; restrict
    # its inactive configuration to ROME layer 17. Only ROME is exposed here.
    hparams["memit"]["layers"] = hparams["rome"]["layers"].copy()
    base = GPT2LMHeadModel.from_pretrained(model_dir, use_safetensors=True, local_files_only=True,
                                            attn_implementation="eager").eval().requires_grad_(False).cpu().float()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    chunks = {layer: [] for layer in set(hparams["rome"]["layers"] + hparams["memit"]["layers"])}
    hooks = []
    for layer, collected in chunks.items():
        def collect(module, args, outputs, collected=collected):
            collected.append(args[0].reshape(-1, args[0].shape[-1]).double())
        hooks.append(base.get_submodule(hparams["rome"]["rewrite_module_tmp"].format(layer)).register_forward_hook(collect))
    try:
        with torch.inference_mode():
            for sentence in ref["calibration"]:
                base(**tok(sentence, return_tensors="pt"), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    del base
    artifacts = {}
    info = {}
    for layer, collected in sorted(chunks.items()):
        x = torch.cat(collected)
        covariance = x.T @ x
        covariance.div_(len(x))
        ridge = 0.01 * float(covariance.diagonal().mean())
        covariance.diagonal().add_(ridge)
        relative = f"work/covariance-{layer}.npz"
        np.savez(output / relative, covariance=covariance.numpy())
        artifacts[relative] = file_hash(output / relative)
        info[str(layer)] = {"tokens": len(x), "ridge": ridge, "shape": list(covariance.shape)}
        del covariance
    save(output / "summary.json", {"binary_artifacts": artifacts})
    save(output / "run.json", {"model": MODEL, "model_revision": REV, "model_sha256": SHA,
         "active_algorithm": "rome", "inactive_memit_layers_for_covariance_loader": hparams["memit"]["layers"],
         "model_files": {name:file_hash(model_dir/name) for name in FILES},
         "upstream_commit": ref["upstream_commit"], "upstream_files": ref["upstream_files"],
         "hparams": hparams, "contexts": ref["contexts"], "calibration": ref["calibration"], "covariance": info,
         "torch": torch.__version__, "device": "cpu", "storage": "float32", "accumulation": "float64",
         "threads": torch.get_num_threads(), "script_sha256": file_hash(Path(__file__))})


def main():
    args = arguments()
    repo, workspace = args.repo.resolve(), args.workspace.resolve()
    sys.path.insert(0, str(repo / "scripts"))
    import live_precision_chain as chain
    from live_precision_editor import LiveEditor
    workspace.mkdir(parents=True, exist_ok=True)
    model_dir = workspace / "gpt2-xl"
    reference = workspace / "calibration"
    if args.stage == "download":
        snapshot_download(MODEL, revision=REV, local_dir=model_dir, allow_patterns=FILES)
        verify_model(model_dir, chain.file_hash)
        return
    torch.set_num_threads(1)
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if args.stage == "calibrate":
        calibrate(repo, model_dir, reference, repo / "work/upstream-memit", chain.file_hash, chain.save)
        published = args.out / "calibration"
        published.mkdir(parents=True, exist_ok=False)
        for path in reference.glob("*.json"):
            shutil.copyfile(path, published / path.name)
        return
    if not args.algorithm or not args.precision:
        raise ValueError("Select qualifying algorithm and precision")
    verify_model(model_dir, chain.file_hash)
    # Each of three fixtures stores three 6400x1600 FP32 arrays. Allow for
    # a full-size correction in *both* the receipt and fixture in each cell.
    ensure_space(workspace, 3 * 5 * 6400 * 1600 * 4 + (1 << 24))
    name = args.algorithm + "-" + args.precision
    out, scratch = args.out / name, workspace / name
    out.mkdir(parents=True, exist_ok=False)
    scratch.mkdir(exist_ok=False)
    editor = LiveEditor(model_dir, repo / "work/upstream-memit-cpu", reference,
                        scratch, args.device, args.precision)
    shutil.copyfile(scratch/"author_live_precision.diff",out/"author_live_precision.diff")
    panel = repo / "experiments/novel_information_panel.json"
    cases = json.loads(panel.read_text())["cases"]
    chain.save(out/"run.json", dict(editor.metadata, algorithm=args.algorithm, precision=args.precision,
        platform=platform.platform(), plan_sha256=chain.file_hash(repo / "experiments/live_scale_plan.md"),
        source_sha256=chain.file_hash(Path(__file__)), panel_sha256=chain.file_hash(panel),
        scripts={f.name:chain.file_hash(f) for f in sorted((repo/"scripts").glob("live_precision*.py"))},
        fallback=os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK","0"), seeds=[7],
        deterministic=torch.are_deterministic_algorithms_enabled(), threads=torch.get_num_threads(),
        source_commit=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()))
    baseline = chain.evaluate(editor.model, editor.tok, cases)
    repeat = chain.evaluate(editor.model, editor.tok, cases)
    chain.save(out/"baseline.json", baseline)
    chain.save(out/"no-edit.json", repeat)
    if not chain.same(baseline, repeat):
        raise RuntimeError("No-edit repeat mismatch")
    hp = editor.hparams[args.algorithm]
    names = [hp.rewrite_module_tmp.format(layer)+".weight" for layer in hp.layers]
    originals = {name:editor.model.get_parameter(name).detach().cpu().clone() for name in names}
    rows = []
    for index, case in enumerate(cases):
        label = case["case_id"]
        start = time.perf_counter()
        row = chain.run_cell(editor, cases, index, args.algorithm, args.precision, baseline,
                             originals, out/label, scratch/label)
        row["wall_seconds_including_evaluation_hashes_and_io"] = time.perf_counter() - start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        row["process_peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
        chain.save(out/label/"row.json", row)
        print(label, row.get("exact"), row.get("next_B"),
              round(row["wall_seconds_including_evaluation_hashes_and_io"], 1), flush=True)
        rows.append(row)
        chain.save(out/"summary.json", rows)
    return 0 if all(row.get("complete") for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
