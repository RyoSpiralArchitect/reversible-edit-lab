"""Separate floating-point rollback error from later-edit dependency on history."""
import argparse
import contextlib
import hashlib
import importlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import types
import uuid

import numpy as np
from reversible_edit.cost_experiments import THREAD_ENV
from reversible_edit.receipts import tensor_digest
from reversible_edit.roundoff import make_roundoff_patch, apply_roundoff_patch, RoundoffPatch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("factual", ROOT / "scripts/factual_edit_chain.py")
chain = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chain)


def request(subject, target, prompt="The capital of {} is"):
    return {"subject": subject, "prompt": prompt, "target_new": {"str": " " + target}}


PAIRS = [
    {"id": "different_subjects", "A": request("Spain", "Oslo"), "B": request("Canada", "Rome")},
    {"id": "conflicting_targets", "A": request("Spain", "Oslo"), "B": request("Spain", "Tokyo")},
    {"id": "different_relations", "A": request("Charles Dickens", "French", "The native language of {} is"), "B": request("Canada", "Rome")},
]
PROBES = [
    ("spain", "The capital of Spain is", [" Oslo", " Tokyo", " Madrid"]),
    ("canada", "The capital of Canada is", [" Rome", " Ottawa"]),
    ("dickens", "The native language of Charles Dickens is", [" French", " English"]),
    ("spain_paraphrase", "Spain has its capital in", [" Oslo", " Tokyo", " Madrid"]),
    ("canada_paraphrase", "Canada has its capital in", [" Rome", " Ottawa"]),
    ("dickens_paraphrase", "Charles Dickens wrote primarily in", [" French", " English"]),
    ("germany", "The capital of Germany is", [" Berlin"]),
    ("france", "The capital of France is", [" Paris"]),
    ("control_sequence", "1, 2, 3, 4,", [" 5"]),
    ("control_days", "Monday, Tuesday, Wednesday,", [" Thursday"]),
    ("control_hot", "The opposite of hot is", [" cold"]),
    ("control_up", "The opposite of up is", [" down"]),
]


C_REQUESTS = {
    "same_relation": ("france", request("France", "Lisbon")),
    "different_relation": ("brazil", request("Brazil", "German", "The primary language of {} is")),
}
PROBES[7][2].append(" Lisbon")
PROBES.append(("brazil", "The primary language of Brazil is", [" German", " Portuguese"]))
B_PROBES = {"Canada": ("canada", "canada_paraphrase", " Ottawa"),
            "Spain": ("spain", "spain_paraphrase", " Madrid")}

def phrase_prefix(generated, target):
    return bool(target) and re.match(re.escape(target) + r"(?=$|[\s.,!?;:\"')\]])", generated) is not None


def direct_xor_record(original, edited):
    """Matched zlib ablation: old XOR edited bits, without a factor predictor."""
    stream = io.BytesIO()
    patch = make_roundoff_patch(original, edited, "float32").to_bytes()
    np.savez_compressed(stream, patch=np.frombuffer(patch, dtype=np.uint8))
    return stream.getvalue()


def restore_direct_xor(edited, blob):
    patch = RoundoffPatch.from_bytes(chain.arrays(io.BytesIO(blob))["patch"].tobytes())
    return apply_roundoff_patch(edited, patch)


class ArtifactStore:
    """Immutable NPZ files, sharing verified identical bytes via hard links."""
    @staticmethod
    def digest(path):
        result = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                result.update(chunk)
        return result.hexdigest()

    def __init__(self, roots=()):
        self.paths = {}
        self.shared = 0
        for root in roots:
            for path in sorted(Path(root).glob("*.npz")):
                if path.is_file() and not path.is_symlink():
                    self.paths.setdefault((path.stat().st_size, self.digest(path)), path)

    def write(self, path, blob):
        if path.exists():
            raise FileExistsError(path)
        key = (len(blob), hashlib.sha256(blob).hexdigest())
        previous = self.paths.get(key)
        if previous is not None:
            if self.digest(previous) != key[1]:
                raise ValueError("immutable artifact changed")
            os.link(previous, path)
            self.shared += 1
        else:
            with path.open("xb") as handle:
                handle.write(blob)
            self.paths[key] = path

    def save(self, path, **arrays):
        stream = io.BytesIO()
        np.savez(stream, **arrays)
        self.write(path, stream.getvalue())

    def adopt(self, path):
        """Share an already written worker output, preserving its exact bytes."""
        key = (path.stat().st_size, self.digest(path))
        previous = self.paths.get(key)
        if previous is not None and previous.stat().st_ino != path.stat().st_ino:
            if self.digest(previous) != key[1]:
                raise ValueError("immutable artifact changed")
            temporary = path.with_name(path.name + ".share-" + uuid.uuid4().hex)
            os.link(previous, temporary)
            os.replace(temporary, path)
            self.shared += 1
        else:
            self.paths[key] = path


def main(followup=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, default=ROOT / "results/20261110_factual_chain")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reuse-artifacts", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    if args.out.exists():
        parser.error("out must be new")
    ref = json.loads((args.reference_run / "run.json").read_text())
    old_summary = json.loads((args.reference_run / "summary.json").read_text())
    model_pins = json.loads((ROOT / "results/20261110_novel_information/run.json").read_text())["model_files"]
    for name, digest in model_pins.items():
        if chain.digest_file(args.model_dir / name) != digest:
            raise ValueError("pinned model file mismatch: " + name)
    upstream = args.upstream.resolve()
    for name, digest in ref["upstream_files"].items():
        if chain.digest_file(upstream / name) != digest:
            raise ValueError("pinned upstream file mismatch: " + name)
    import torch
    import transformers
    from transformers import AutoTokenizer, GPT2LMHeadModel

    torch.set_num_threads(1)
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(upstream))
    stats = types.ModuleType("rome.layer_stats")
    def disabled(*args, **kwargs):
        raise RuntimeError("use declared frozen covariance")
    stats.layer_stats = disabled
    sys.modules["rome.layer_stats"] = stats
    rm = importlib.import_module("rome.rome_main")
    cu = importlib.import_module("rome.compute_u")
    mm = importlib.import_module("memit.memit_main")
    rm.CONTEXT_TEMPLATES_CACHE = ref["contexts"]
    mm.CONTEXT_TEMPLATES_CACHE = [ref["contexts"]]
    hp = {"rome": rm.ROMEHyperParams(**ref["hparams"]["rome"]), "memit": mm.MEMITHyperParams(**ref["hparams"]["memit"])}
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = GPT2LMHeadModel.from_pretrained(args.model_dir, local_files_only=True, use_safetensors=True, attn_implementation="eager").eval()
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    params = dict(model.named_parameters())
    names = [f"transformer.h.{layer}.mlp.c_proj.weight" for layer in [4, 5, 6]]
    base = {n: params[n].detach().clone() for n in names}
    out = args.out.resolve()
    out.mkdir(parents=True)
    work = out / "work"
    work.mkdir()
    storage = ArtifactStore([p.resolve() for p in args.reuse_artifacts])
    covariance, covariance_info = {}, {}
    for layer in [4, 5, 6]:
        name = f"transformer.h.{layer}.mlp.c_proj"
        filename = f"work/covariance-{layer}.npz"
        cached = args.reference_run / filename
        if cached.exists():
            if chain.digest_file(cached) != old_summary["binary_artifacts"][filename]:
                raise ValueError("covariance hash mismatch")
            c = torch.from_numpy(chain.arrays(cached)["covariance"])
        else:
            chunks = []
            def collect(module, inputs, output):
                chunks.append(inputs[0].detach().reshape(-1, 3072).double())
            hook = model.transformer.h[layer].mlp.c_proj.register_forward_hook(collect)
            try:
                with torch.no_grad():
                    for sentence in ref["calibration"]:
                        model(**tok(sentence, return_tensors="pt"), use_cache=False)
            finally:
                hook.remove()
            x = torch.cat(chunks)
            c = x.T @ x / len(x)
            c += .01 * float(c.diag().mean()) * torch.eye(3072, dtype=torch.float64)
        covariance[name] = c
        covariance_info[name] = tensor_digest(c.numpy())
        # Keep the covariance hashes, not duplicate covariance blobs.
    inverse = {n: torch.linalg.inv(c).float() for n, c in covariance.items()}
    cu.get_inv_cov = lambda model, tok, name, *args: inverse[name]
    mm.get_cov = lambda model, tok, name, *args, **kwargs: covariance[name]
    target_ids = {}
    for _, _, targets in PROBES:
        for target in targets:
            ids = tok.encode(target, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError("this fixed panel requires single-token targets: " + target)
            target_ids[target] = ids[0]
    manifest = {"source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "script_sha256": chain.digest_file(__file__), "receipt_helper_sha256": chain.digest_file(chain.__file__),
                "model": ref["model"], "model_revision": ref["model_revision"], "model_files": model_pins,
                "upstream_commit": ref["upstream_commit"], "upstream_files": ref["upstream_files"],
                "reference_manifest_sha256": chain.digest_file(args.reference_run / "run.json"),
                "torch": torch.__version__, "transformers": transformers.__version__, "numpy": np.__version__,
                "hparams": ref["hparams"], "calibration": ref["calibration"], "covariance": covariance_info,
                "contexts": ref["contexts"], "pairs": PAIRS, "probes": PROBES, "max_new_tokens": 6, "C_requests": C_REQUESTS,
                "artifact_storage": "metrics, hashes and optimization logs; weight copies and logits are in memory",
                "scope": "six fixed A/B chains and two fresh C fixtures; exploratory, not a generalization claim"}
    (out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def state():
        h = hashlib.sha256()
        for n, p in model.state_dict().items():
            h.update(n.encode())
            h.update(p.detach().numpy().tobytes())
        return h.hexdigest()

    def set_weights(weights):
        with torch.no_grad():
            for n, p in weights.items():
                params[n].copy_(p)

    def evaluate(label):
        rows, first = [], []
        with torch.no_grad():
            for probe_id, prompt, targets in PROBES:
                ids = torch.tensor([tok.encode(prompt, add_special_tokens=False)])
                generated = []
                for step in range(6):
                    logits = model(input_ids=ids, use_cache=False).logits[0, -1]
                    if step == 0:
                        first.append(logits.numpy().copy())
                    token = int(logits.argmax())
                    generated.append(token)
                    ids = torch.cat([ids, torch.tensor([[token]])], dim=1)
                    if token == tok.eos_token_id:
                        break
                text = tok.decode(generated)
                logits = torch.from_numpy(first[-1])
                scores = {t: {"probability": float(logits.softmax(-1)[target_ids[t]]),
                              "rank": int((logits > logits[target_ids[t]]).sum())+1,
                              "word_prefix": phrase_prefix(text, t)} for t in targets}
                rows.append({"id": probe_id, "prompt": prompt, "generated": text, "generated_ids": generated, "targets": scores})
        matrix = np.stack(first)
        # Full first logits are kept in memory for paired measurements.
        weights = {n: params[n].detach().clone() for n in names}
        # Do not persist additional weight copies.
        return {"state_digest": state(), "logits_digest": tensor_digest(matrix), "probes": rows}, matrix, weights

    def edit(algorithm, req, label):
        before_digest = state()
        originals = {n: params[n].detach().clone() for n in names}
        torch.manual_seed(7)
        start = time.perf_counter()
        with (out / (label + "-optimization.txt")).open("w") as log, contextlib.redirect_stdout(log):
            factors = rm.execute_rome(model, tok, req, hp[algorithm]) if algorithm == "rome" else mm.execute_memit(model, tok, [req], hp[algorithm])
        seconds = time.perf_counter() - start
        if state() != before_digest:
            raise RuntimeError("author execute failed restoration invariant")
        records = {}
        with torch.no_grad():
            for n, (key, value) in factors.items():
                if algorithm == "rome":
                    key, value = key[:, None], value[:, None]
                update = (key @ value.T).float()
                params[n].add_(update)
                records[n] = {"original": originals[n].numpy().T.copy(), "edited": params[n].detach().numpy().T.copy(),
                              "left": value.detach().numpy(), "right": key.detach().numpy(), "update": update.numpy().copy()}
                # Keep factors in memory for this pilot.
        return records, seconds

    def prepare_records(records, label):
        paths, sizes = {}, {"checkpoint": 0, "delta_exact": 0, "direct_xor_zlib": 0}
        for n, record in records.items():
            paths[n] = {}
            for method in ["checkpoint", "delta_exact", "direct_xor_zlib"]:
                if method == "direct_xor_zlib":
                    blob = direct_xor_record(record["original"], record["edited"])
                    restored = restore_direct_xor(record["edited"], blob)
                    if tensor_digest(restored) != tensor_digest(record["original"]):
                        raise RuntimeError("direct XOR did not restore")
                else:
                    blob = chain.pack_record(*(record[k] for k in ["original", "edited", "left", "right"]), method)
                path = work / (label + "-" + n + "-" + method + ".npz")
                storage.write(path, blob)
                paths[n][method] = path
                sizes[method] += len(blob)
        return paths, sizes

    def rewind(paths, method, label):
        start = time.perf_counter()
        worker_times = []
        for i, (n, methods) in enumerate(reversed(list(paths.items()))):
            edited_path = work / (label + f"-{i}-live.npz")
            restored_path = work / (label + f"-{i}-restored.npz")
            storage.save(edited_path, weight=params[n].detach().numpy().T.copy())
            process = subprocess.run([sys.executable, "-I", chain.__file__, "--undo", "--edited", str(edited_path), "--record", str(methods[method]), "--out", str(restored_path)], env=dict(os.environ, **THREAD_ENV), capture_output=True, text=True, timeout=120)
            if process.returncode:
                raise RuntimeError(process.stderr)
            storage.adopt(restored_path)
            worker_times.append(json.loads(process.stdout))
            with torch.no_grad():
                params[n].copy_(torch.from_numpy(chain.arrays(restored_path)["weight"].T.copy()))
        return {"parent_wall_seconds": time.perf_counter()-start, "workers": worker_times}

    def comparison(current, logits, weights, reference, reference_logits, reference_weights):
        base_lp = torch.from_numpy(reference_logits).double().log_softmax(-1)
        current_lp = torch.from_numpy(logits).double().log_softmax(-1)
        errors = {n: float((weights[n].double()-reference_weights[n].double()).norm()/reference_weights[n].double().norm()) for n in names}
        return {"state_bitwise": current["state_digest"] == reference["state_digest"],
                "logits_bitwise": current["logits_digest"] == reference["logits_digest"],
                "max_abs_logit_error": float(np.max(np.abs(logits-reference_logits))),
                "mean_kl_reference_to_arm": float((base_lp.exp() * (base_lp-current_lp)).sum(-1).mean()),
                "relative_weight_errors": errors,
                "same_generations": sum(x["generated_ids"] == y["generated_ids"] for x, y in zip(current["probes"], reference["probes"], strict=True)),
                "probe_count": len(PROBES)}


    # Validate the panel before looking at any edit outcomes.
    (out / "protocol.json").write_text(json.dumps({
        "C": C_REQUESTS, "B_probes": B_PROBES,
        "weights": "Verified exact undo B then A; stale B replay vs fresh B and independently optimized B-only.",
        "scores": "Fixed target minus original alternative first-token logit; difference of pre/post changes. Also actual word-prefix success, unchanged anchor probes and before/after KL.",
        "scope": "Exploratory CPU FP32 pilot on the six previously used A/B fixtures, crossed with two C requests. No tuning or selective exclusion. Synthetic target facts."
    }, indent=2) + "\n")
    base_state = state()
    ix = {probe[0]: i for i, probe in enumerate(PROBES)}
    controls = [ix[p[0]] for p in PROBES if p[0].startswith("control_")]

    def undo(records):
        with torch.no_grad():
            for n, r in reversed(list(records.items())):
                payload = chain.pack_record(*(r[k] for k in ["original", "edited", "left", "right"]), "delta_exact")
                live = params[n].detach().numpy().T.copy()
                restored = chain.restore(live, chain.arrays(io.BytesIO(payload)))
                params[n].copy_(torch.from_numpy(restored.T.copy()))

    def metrics(before, before_logits, after, after_logits, pair, c_id, c_target):
        b_target = pair["B"]["target_new"]["str"]
        b_id, b_para, b_alt = B_PROBES[pair["B"]["subject"]]
        def observe(probe, t, alt=None):
            i = ix[probe]
            prior, later = before["probes"][i], after["probes"][i]
            r = {"before_prefix": prior["targets"][t]["word_prefix"], "after_prefix": later["targets"][t]["word_prefix"],
                 "before_text": prior["generated"], "after_text": later["generated"],
                 "before_probability": prior["targets"][t]["probability"], "after_probability": later["targets"][t]["probability"]}
            if alt is not None:
                k, j = target_ids[t], target_ids[alt]
                r["before_margin"] = float(before_logits[i,k])-float(before_logits[i,j])
                r["after_margin"] = float(after_logits[i,k])-float(after_logits[i,j])
                r["delta_margin"] = r["after_margin"]-r["before_margin"]
            return r
        a = torch.from_numpy(before_logits[controls]).double().log_softmax(-1)
        b = torch.from_numpy(after_logits[controls]).double().log_softmax(-1)
        kl = (a.exp()*(a-b)).sum(-1)
        return {"B": observe(b_id,b_target,b_alt), "B_paraphrase": observe(b_para,b_target,b_alt),
                "C": observe(c_id,c_target),
                "controls": [{"id":before["probes"][j]["id"],
                              "same":before["probes"][j]["generated_ids"] == after["probes"][j]["generated_ids"],
                              "kl_before_after":float(k)} for j,k in zip(controls,kl,strict=True)]}

    result = {"base_state": base_state, "rows": []}
    def save():
        tmp = out / "results.next"
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(out / "results.json")

    for algorithm in ("rome", "memit"):
        for pair in PAIRS:
            label = algorithm + "-" + pair["id"]
            set_weights(base)
            assert state() == base_state
            edit(algorithm, pair["B"], label+"-independent-B")
            ref, ref_logits, ref_weights = evaluate(label+"-independent-B")
            set_weights(base)
            a_factors, _ = edit(algorithm, pair["A"], label+"-A")
            after_a = state()
            b_factors, _ = edit(algorithm, pair["B"], label+"-B-after-A")
            undo(b_factors)
            assert state() == after_a
            undo(a_factors)
            assert state() == base_state
            with torch.no_grad():
                for n, r in b_factors.items():
                    params[n].add_(torch.from_numpy(r["update"]))
            stale, stale_logits, stale_weights = evaluate(label+"-stale-B")
            set_weights(base)
            fresh_factors, _ = edit(algorithm, pair["B"], label+"-recomputed-B")
            fresh, fresh_logits, fresh_weights = evaluate(label+"-recomputed-B")
            assert fresh["state_digest"] == ref["state_digest"]
            assert fresh["logits_digest"] == ref["logits_digest"]
            assert fresh["probes"] == ref["probes"]
            row = {"algorithm":algorithm,"pair":pair,"exact_undo_base_verified":True,
                   "recomputed_matches_independent_B":True, "pre_B":{"stale":stale,"fresh":fresh}, "trials":[]}
            result["rows"].append(row)
            for c_name, (c_id, c_req) in C_REQUESTS.items():
                trial = {"C_request":c_name,"branches":{}}
                c_factors = {}
                for key, before, bl, weights in [("stale",stale,stale_logits,stale_weights),("fresh",fresh,fresh_logits,fresh_weights)]:
                    tag = label+"-"+c_name+"-"+key
                    set_weights(weights)
                    ctl, _, _ = evaluate(tag+"-no-C")
                    assert ctl == before
                    c_factors[key], _ = edit(algorithm, c_req, tag+"-edit-C")
                    after, al, _ = evaluate(tag+"-after-C")
                    trial["branches"][key] = metrics(before,bl,after,al,pair,c_id,c_req["target_new"]["str"])
                    trial["branches"][key]["post_state"] = after["state_digest"]
                    trial["branches"][key]["post_logits"] = after["logits_digest"]
                if followup is not None:
                    followup(torch=torch, model=model, tok=tok, params=params, out=out, set_weights=set_weights,
                             states={"stale": stale_weights, "fresh": fresh_weights},
                             b_factors={"stale": b_factors, "fresh": fresh_factors},
                             c_factors=c_factors, algorithm=algorithm, pair=pair, c_name=c_name,
                             c_req=c_req, pilot=trial)
                for key in ("B", "B_paraphrase"):
                    trial[key+"_response_difference"] = trial["branches"]["stale"][key]["delta_margin"] - trial["branches"]["fresh"][key]["delta_margin"]
                row["trials"].append(trial)
                save()
                print(label, c_name, trial["B_response_difference"], trial["B_paraphrase_response_difference"], flush=True)

if __name__ == "__main__":
    main()
