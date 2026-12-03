"""Live, single-request mixed-precision ROME/MEMIT on the pinned GPT-2.

The author implementation is materialized under the run's scratch directory
from the verified compatibility copy. Only the substitutions below are applied.
Activations and stored weights use the selected dtype. The latent, loss,
representation averages and final factor products use FP32. The MEMIT linear
solve and ROME covariance inverse run on the CPU in FP64.
"""
from __future__ import annotations

import difflib
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import types

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, GPT2LMHeadModel


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def replace_checked(source, old, new, count=1):
    if source.count(old) != count:
        raise ValueError(f"Unexpected upstream source near {old!r}")
    return source.replace(old, new)


def adapt(relative, source):
    """Checked substitutions on the fixed source used by the previous CPU run."""
    if relative in {"rome/compute_v.py", "memit/compute_z.py"}:
        source = replace_checked(source, '.to("cpu")', '.to(next(model.parameters()).device)', 2)
        source = replace_checked(source, 'device="cpu"', 'device=next(model.parameters()).device', 2)
        source = replace_checked(source, 'requires_grad=True, device=', 'dtype=torch.float32, requires_grad=True, device=')
        source = replace_checked(source, 'lookup_idxs[0]].detach().clone()', 'lookup_idxs[0]].detach().float().clone()')
        source = replace_checked(source, 'log_softmax(kl_logits,', 'log_softmax(kl_logits.float(),')
        # The MPS gather backward uses scatter_reduce without a deterministic
        # implementation. Gather on CPU and copy the selected scalars back;
        # both transfers preserve gradients and all selected FP32 log-probs.
        source = replace_checked(source, "loss = torch.gather(\n            log_probs,",
                                 "loss = torch.gather(\n            log_probs.cpu(),")
        source = replace_checked(source, "rewriting_targets, 0).unsqueeze(2),",
                                 "rewriting_targets, 0).unsqueeze(2).cpu(),")
        source = replace_checked(source, ").squeeze(2)", ").squeeze(2).to(log_probs.device)")
    if relative == "rome/compute_v.py":
        source = replace_checked(source, "from matplotlib.style import context\n", "")
        source = replace_checked(source, "log_softmax(logits,", "log_softmax(logits.float(),")
    if relative == "memit/compute_z.py":
        source = replace_checked(source, "log_softmax(ln_f(full_repr) @ lm_w + lm_b,",
                                 "log_softmax((ln_f(full_repr) @ lm_w + lm_b).float(),")
    if relative == "rome/repr_tools.py":
        source = replace_checked(source, "cur_repr[i][idx_list].mean(0)",
                                 "cur_repr[i][idx_list].float().mean(0)")
    if relative == "memit/memit_main.py":
        source = replace_checked(source, "layer_ks.double(),", "layer_ks.cpu().double(),")
        source = replace_checked(source, "targets.double(),", "targets.cpu().double(),")
        # GPT-2 Conv1D stores [in, out]. Match the final receipt write exactly.
        source = replace_checked(source, "upd_matrix = resid @ adj_k.T",
                                 """device = next(model.parameters()).device
        upd_matrix = adj_k.float().contiguous().to(device) @ resid.float().contiguous().to(device).T""")
        source = replace_checked(source, "weights_copy[weight_name] + upd_matrix.float()",
                                 "weights_copy[weight_name].float() + upd_matrix")
        source = replace_checked(source, "        torch.cuda.empty_cache()\n", "")
    return source


def prepare_author(upstream, scratch, reference):
    """Verify every imported source before preparing isolated author modules."""
    hashes = {str(p.relative_to(upstream)): file_hash(p) for p in sorted(upstream.rglob("*.py"))}
    if hashes != reference["upstream_files"]:
        raise ValueError("Upstream CPU copy does not match the recorded author sources")
    location = scratch / "author_live_precision"
    location.mkdir(parents=True, exist_ok=True)
    changes = []
    for name in ["globals.yml", "LICENSE"]:
        shutil.copyfile(upstream / name, location / name)
    patched = {}
    for name in hashes:
        before = (upstream / name).read_text()
        after = adapt(name, before)
        path = location / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(after)
        patched[name] = file_hash(path)
        changes.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                            "cpu/" + name, "live/" + name))
    diff_file = scratch / "author_live_precision.diff"
    diff_file.write_text("".join(changes))
    return location, {"base_files": hashes, "adapted_files": patched,
                      "adaptation_diff_sha256": file_hash(diff_file)}


def install_author(location, expected_files):
    # These pinned packages import one another by absolute names. If another
    # editor was constructed in this worker, require identical loaded sources.
    for name, mod in list(sys.modules.items()):
        if name.split(".")[0] in {"rome", "memit", "util"}:
            path = getattr(mod, "__file__", None)
            if not path and name == "rome.layer_stats" and getattr(mod, "_frozen_cov", False):
                continue
            if not path:
                raise RuntimeError(f"Module without verified origin: {name}")
            rel = name.replace(".", "/")
            rel += "/__init__.py" if hasattr(mod, "__path__") else ".py"
            if rel not in expected_files or file_hash(path) != expected_files[rel]:
                raise RuntimeError(f"Conflicting imported module: {name}")
    sys.path.insert(0, str(location))
    # Covariances are frozen from the earlier, verified calibration.
    stats = types.ModuleType("rome.layer_stats")
    def disabled_stats(*args, **kwargs):
        raise RuntimeError("Only the frozen covariance matrices may be used")
    stats.layer_stats = disabled_stats
    stats._frozen_cov = True
    sys.modules[stats.__name__] = stats
    return tuple(importlib.import_module(name) for name in
                 ("rome.rome_main", "rome.compute_u", "memit.memit_main"))


class LiveEditor:
    def __init__(self, model_dir: Path, upstream_cpu: Path, reference_dir: Path,
                 scratch: Path, device: str, precision: str):
        self.device = torch.device(device)
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16,
                 "fp32": torch.float32, "bf16": torch.bfloat16}[precision.lower()]
        reference = json.loads((reference_dir / "run.json").read_text())
        checksums = json.loads((reference_dir / "summary.json").read_text())["binary_artifacts"]
        files = {p.name: file_hash(p) for p in sorted(model_dir.iterdir()) if p.is_file()}
        if files.get("model.safetensors") != reference["model_sha256"]:
            raise ValueError("Unexpected base model")
        location, provenance = prepare_author(upstream_cpu.resolve(), scratch, reference)
        self.rome, self.compute_u, self.memit = install_author(location, provenance["adapted_files"])
        self.tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "right"
        self.model = GPT2LMHeadModel.from_pretrained(
            model_dir, local_files_only=True, use_safetensors=True, attn_implementation="eager"
        ).eval().requires_grad_(False).to(device=self.device, dtype=dtype)
        self.model.config.use_cache = False
        self.hparams = {
            "rome": self.rome.ROMEHyperParams(**reference["hparams"]["rome"]),
            "memit": self.memit.MEMITHyperParams(**reference["hparams"]["memit"]),
        }
        self.contexts = reference["contexts"]
        self.cov = {}
        covariance_hashes = {}
        for layer in self.hparams["memit"].layers:
            relative = f"work/covariance-{layer}.npz"
            path = reference_dir / relative
            covariance_hashes[relative] = file_hash(path)
            if covariance_hashes[relative] != checksums[relative]:
                raise ValueError(f"Unexpected covariance for layer {layer}")
            name = self.hparams["memit"].rewrite_module_tmp.format(layer)
            with np.load(path, allow_pickle=False) as data:
                self.cov[name] = torch.from_numpy(data["covariance"])
        self.inverse = {name: torch.linalg.inv(self.cov[name]).float().to(self.device)
                        for layer in self.hparams["rome"].layers
                        for name in [self.hparams["rome"].rewrite_module_tmp.format(layer)]}
        self.metadata = {
            "device": str(self.device), "dtype": str(dtype), "torch": torch.__version__,
            "transformers": transformers.__version__, "author": provenance,
            "upstream_commit": reference["upstream_commit"], "model_files": files,
            "model_revision": reference["model_revision"], "frozen_covariances": covariance_hashes,
            "reference_manifest_sha256": file_hash(reference_dir / "run.json"),
            "hparams": reference["hparams"], "contexts": self.contexts,
            "editor_sha256": file_hash(__file__),
            "precision_policy": "Model forward in storage dtype; FP32 latent, representation averages, log-softmax, objective and write arithmetic; deterministic NLL gather on CPU; fixed CPU FP64 covariance solve/inverse; FP32 returned factors.",
        }

    def update(self, left, right):
        """FP32 product in native GPT-2 stored weight orientation."""
        return left.to(self.device).float().contiguous() @ right.to(self.device).float().contiguous().T

    def edit(self, algorithm, case):
        """Optimize then apply one edit, returning the actual factors just written."""
        hp = self.hparams[algorithm]
        request = {key: case[key] for key in ["subject", "prompt", "target_new"]}
        self.compute_u.get_inv_cov = lambda model, tok, name, *args: self.inverse[name]
        self.memit.get_cov = lambda model, tok, name, *args, **kwargs: self.cov[name]
        self.rome.CONTEXT_TEMPLATES_CACHE = self.contexts
        self.memit.CONTEXT_TEMPLATES_CACHE = [self.contexts]
        torch.manual_seed(7)
        params = {hp.rewrite_module_tmp.format(layer) + ".weight":
                  self.model.get_parameter(hp.rewrite_module_tmp.format(layer) + ".weight")
                  for layer in hp.layers}
        originals = {k: p.detach().clone() for k, p in params.items()}
        try:
            if algorithm == "rome":
                optimized = self.rome.execute_rome(self.model, self.tok, request, hp)
            else:
                optimized = self.memit.execute_memit(self.model, self.tok, [request], hp)
            if optimized.keys() != params.keys():
                raise ValueError("Unexpected edited layers")
            records = {}
            with torch.no_grad():
                for name, p in params.items():
                    if not torch.equal(originals[name].view(torch.uint8), p.view(torch.uint8)):
                        raise RuntimeError(f"Author optimizer did not restore temporary writes to {name}")
                    key, value = optimized[name]
                    if algorithm == "rome":
                        key, value = key[:, None], value[:, None]
                    left = key.detach().to(device="cpu", dtype=torch.float32).contiguous()
                    right = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
                    update = self.update(left, right)
                    if update.shape != p.shape or not update.isfinite().all().item():
                        raise ValueError(f"Invalid update for {name}")
                    p.copy_((p.float() + update).to(p.dtype))
                    records[name] = (left, right)
            return records
        except Exception:
            with torch.no_grad():
                for name, p in params.items():
                    p.copy_(originals[name])
            raise
