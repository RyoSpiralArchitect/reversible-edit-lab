"""One-way registration, exact rollback, grid, ledger, then sealed evaluation."""
import argparse
import contextlib
import hashlib
import importlib
import io
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import types
from datetime import datetime, timezone

import numpy as np
import torch
import transformers
from transformers import AutoTokenizer, GPT2LMHeadModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edit_c_pilot import chain, tensor_digest
from measure_edit_c_grid import generate
from reversal_design import (ARCHIVE, BANKS, CACHE, DEV, EDITORS, GRID, OUT, PATHS, POLICY,
                             REF, ROOT, arms, cases, check, digest, encode, gain, label, ledger,
                             prefixes, preflight, probes, read, read_lines, save, scheduled)

NAMES = [f"transformer.h.{i}.mlp.c_proj.weight" for i in [4, 5, 6]]


def sha(weights):
    h = hashlib.sha256()
    for name, value in weights.items():
        h.update(name.encode())
        h.update(value.detach().contiguous().numpy().data)
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def inputs():
    files = [ARCHIVE / f for f in ("run.json", "results.json", "followup_protocol.json", "followup.jsonl",
                                  "refinement/followup.jsonl", "requirements.lock")]
    files += [POLICY, POLICY.parent / "DESIGN.md", POLICY.parent / "analysis/summary.json",
              POLICY.parent / "device/mps.jsonl", POLICY.parent / "device/device.json",
              ROOT / "docs/EDIT_C_HOLDOUT.md", OUT / "triples.tsv", OUT / "DESIGN.md"]
    files += [ROOT / "scripts" / (f + ".py") for f in ("edit_c_pilot", "factual_edit_chain",
              "measure_edit_c_grid", "edit_c_observations", "analyze_edit_c_pareto", "audit_edit_c_followup",
              "run_reversal", "reversal_design")]
    files += sorted((ROOT / "src/reversible_edit").glob("*.py"))
    return {str(f.relative_to(ROOT)): digest(f) for f in files}


def runtime():
    return dict(python=platform.python_version(), system=platform.mac_ver()[0], device=torch.backends.mps.get_name(),
                torch=str(torch.__version__), transformers=transformers.__version__, numpy=np.__version__)


def register(tok):
    check(not git("status", "--porcelain"), "commit code first")
    banks = {b: read(ROOT / "work" / (b + ".json")) for b in BANKS}
    save(OUT / "manifest.json", {
        "id": OUT.name, "registered": datetime.now(timezone.utc).isoformat(), "commit": git("rev-parse", "HEAD"),
        "inputs": inputs(), "runtime": runtime(), "sealed": {b: digest(ROOT / "work" / (b + ".json")) for b in BANKS},
        "pins": {k: REF[k] for k in ("model", "model_revision", "model_files", "upstream_commit", "upstream_files",
                                     "hparams", "calibration", "contexts", "covariance")},
        "seed": 7, "execution": "CPU FP32 editor + composition, MPS eager FP32, CPU FP64 KL(pre||post) nats",
        "decode": "right padding, 6 greedy tokens or EOS, word prefix", "grid": GRID, "cases": cases(),
        "development": DEV, "targets": preflight(banks, tok)})


def committed(name):
    rel = str((OUT / name).relative_to(ROOT))
    check(git("rev-parse", "HEAD:" + rel) == git("hash-object", rel), "uncommitted " + name)


def load_model(args):
    model = GPT2LMHeadModel.from_pretrained(args.model_dir, local_files_only=True,
                                           use_safetensors=True, attn_implementation="eager").eval()
    model.config.use_cache = False
    model.requires_grad_(False)
    check(sha(model.state_dict()) == read(ARCHIVE / "results.json")["base_state"], "base drift")
    return model


def prepare(args, tok):
    """Fit rank updates on CPU. Release an arm only after all of its checks."""
    CACHE.mkdir()
    out = CACHE
    ref = REF
    upstream = args.upstream.resolve()
    model = load_model(args)
    names = NAMES
    params = dict(model.named_parameters())
    base = {n: params[n].detach().clone() for n in names}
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
    covariance = {}
    for layer in [4, 5, 6]:
        name = f"transformer.h.{layer}.mlp.c_proj"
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
        check(tensor_digest(c.numpy()) == ref["covariance"][name], "covariance drift")
    inverse = {n: torch.linalg.inv(c).float() for n, c in covariance.items()}
    cu.get_inv_cov = lambda model, tok, name, *args: inverse[name]
    mm.get_cov = lambda model, tok, name, *args, **kwargs: covariance[name]

    def state():
        return sha(model.state_dict())

    def set_weights(weights):
        with torch.no_grad():
            for n, p in weights.items():
                params[n].copy_(p)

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

    def undo(records):
        with torch.no_grad():
            for n, r in reversed(list(records.items())):
                payload = chain.pack_record(*(r[k] for k in ["original", "edited", "left", "right"]), "delta_exact")
                live = params[n].detach().numpy().T.copy()
                restored = chain.restore(live, chain.arrays(io.BytesIO(payload)))
                params[n].copy_(torch.from_numpy(restored.T.copy()))

    original = read(ARCHIVE / "results.json")
    history = {(row["algorithm"], row["pair"]["id"], t["C_request"]): (row["pre_B"], t["branches"])
               for row in original["rows"] for t in row["trials"]}
    for key, c in cases().items():
        for editor in EDITORS:
            tag = key + "." + editor
            set_weights(base)
            check(state() == original["base_state"], "reset")
            edit(editor, c["B"], tag + "-independent")
            independent = state()
            set_weights(base)
            a, _ = edit(editor, c["A"], tag + "-A")
            after_a = state()
            b, _ = edit(editor, c["B"], tag + "-AB")
            undo(b)
            restored_a = state()
            undo(a)
            restored = state()
            check(restored_a == after_a and restored == original["base_state"], "rollback")
            for path in PATHS:
                name = label((key, editor, path))
                set_weights(base)
                if path == "stale":
                    with torch.no_grad():
                        for n, r in b.items():
                            params[n].add_(torch.from_numpy(r["update"]))
                else:
                    b, _ = edit(editor, c["B"], tag + "-B")
                    check(state() == independent, "independent B")
                before = state()
                delta, _ = edit(editor, c["C"], name + "-C")
                after = state()
                if c["panel"] == "wording":
                    old_pre, old_post = history[editor, c["pair"], c["relation"]]
                    check(before == old_pre[path]["state_digest"] and after == old_post[path]["post_state"],
                          "archived native state mismatch " + name)
                arrays = {k + side + n: r[side] for k, factors in (("B", b), ("C", delta))
                          for n, r in factors.items() for side in ("left", "right")}
                np.savez(CACHE / (name + ".npz"), **arrays)
                hashes = {k: sha({n: torch.from_numpy(v["update"]) for n, v in sorted(f.items())})
                          for k, f in (("B", b), ("C", delta))}
                tmp = CACHE / (name + ".tmp")
                save(tmp, {"arm": [key, editor, path], "base": restored, "after_a": after_a,
                           "undo_b": restored_a, "independent": independent, "pre_full": before,
                           "native_full": after, "updates": hashes})
                tmp.rename(CACHE / (name + ".json"))
                print("prepared", name, flush=True)


def rebuild(arm, base):
    name = label(arm)
    info = read(CACHE / (name + ".json"))
    check(info["arm"] == list(arm), "wrong factors")
    with np.load(CACHE / (name + ".npz"), allow_pickle=False) as arrays:
        updates = {}
        for k in "BC":
            delta = {n: (torch.from_numpy(arrays[k + "right" + n]) @
                         torch.from_numpy(arrays[k + "left" + n]).T).float()
                     for n in NAMES if k + "right" + n in arrays}
            check(delta and sha(delta) == info["updates"][k], "update digest")
            updates[k] = delta
    before = {n: w + updates["B"][n] if n in updates["B"] else w.clone() for n, w in base.items()}

    def compose(g, h):
        values = {n: t.clone() for n, t in before.items()}
        for k, alpha in (("C", g), ("B", h)):
            if alpha:
                for n, u in updates[k].items():
                    values[n].add_(u, alpha=alpha)
        return values

    return info, before, compose


def record(stream, row):
    stream.write(encode(row) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def history():
    return {(r["algorithm"], r["pair"], r["C"], r["path"]): r
            for r in read_lines(POLICY.parent / "device/mps.jsonl") if r["grid"] == "primary"}


class Reader:
    def __init__(self, args, tok):
        model = load_model(args)
        self.base = {n: model.get_parameter(n).detach().clone() for n in NAMES}
        self.gpu = model.to("mps")
        self.tok = tok

    @torch.no_grad()
    def measure(self, arm, c, bank, doses, frozen=None, archived=None):
        info, before, compose = rebuild(arm, self.base)
        pre = sha(before)
        prompts, targets = probes(c, bank)
        encoded = {k: self.tok.encode(p, add_special_tokens=False) for k, p in prompts.items()}
        preimage = {tuple(p["dose"]): p["state"] for p in frozen["eligibility"]} if frozen else {}
        if frozen:
            check(pre == frozen["pre"] and info["updates"] == frozen["updates"], "wrong input")

        def evaluate(weights):
            for n, value in weights.items():
                self.gpu.get_parameter(n).copy_(value)
            output, lp = generate(self.gpu, self.tok, encoded, targets)
            output["prefix"] = prefixes(output["text"], targets)
            return output, lp

        if archived:
            control = archived["before"]
            control["prefix"] = prefixes(control["text"], targets)
            old = {gain(p): p for p in archived["points"]}
        else:
            control, lp = evaluate(before)
            repeated, again = evaluate(before)
            check(control == repeated and torch.equal(lp, again), "nonidentical no-C")
        rows = []
        for g, h in doses:
            check(sha(before) == pre, "pre-C drift")
            weights = compose(g, h)
            state = sha(weights)
            if archived:
                p = old[g, h]
                p["prefix"] = prefixes(p["text"], targets)
            else:
                if frozen:
                    check(state == preimage[g, h], "selected dose drift")
                p, post = evaluate(weights)
                kl = (lp.exp() * (lp - post)).sum(-1)
                p.update(C_gain=g, B_boost=h, kl=dict(zip(encoded, kl.tolist(), strict=True)))
            rows.append(dict(p, pre=pre, state=state))
        return info, {"arm": arm, "device": "mps", "targets": targets, "updates": info["updates"],
                      "source": "archived" if archived else "live", "pre": pre, "before": control, "points": rows}


def develop(args, tok):
    reader, old, trials = Reader(args, tok), history(), cases()
    with (OUT / "development.jsonl").open("x") as stream, (OUT / "rollback.jsonl").open("x") as logs:
        for arm in arms():
            key, editor, path = arm
            c = trials[key]
            start = time.monotonic()
            while not (CACHE / (label(arm) + ".json")).is_file():
                check(time.monotonic() - start < 900 and not (CACHE / "failed").exists(), "no producer")
                time.sleep(1)
            archived = old[editor, c["pair"], c["relation"], path] if c["panel"] == "wording" else None
            info, row = reader.measure(arm, c, DEV, GRID, archived=archived)
            record(logs, info)
            record(stream, row)
            print("grid", label(arm), time.strftime("%H:%M:%S"), flush=True)


def test_sealed(args, tok):
    for name in ("development.jsonl", "rollback.jsonl", "ledger.json"):
        committed(name)
    frozen = read(OUT / "ledger.json")
    check(encode(frozen) == encode(ledger()), "ledger drift")
    trials = cases()
    for name in BANKS:
        path = ROOT / "work" / (name + ".json")
        check(digest(path) == read(OUT / "manifest.json")["sealed"][name], "bank drift")
        with (OUT / (name + ".json")).open("xb") as out:
            out.write(path.read_bytes())
    banks = {b: read(OUT / (b + ".json")) for b in BANKS}
    check(preflight(banks, tok) == read(OUT / "manifest.json")["targets"], "prompt drift")
    reader = Reader(args, tok)
    for name in BANKS:
        with (OUT / (name + ".jsonl")).open("x") as stream:
            for arm in arms():
                entry = frozen["arms"][label(arm)]
                doses = scheduled(entry, name)
                if doses:
                    _, row = reader.measure(arm, trials[arm[0]], banks[name], doses, frozen=entry)
                    record(stream, row)
                print(name, label(arm), len(doses), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("register", "prepare", "develop", "lock", "test"))
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--upstream", type=Path, default=ROOT / "work/upstream")
    args = parser.parse_args()
    check(torch.backends.mps.is_available() and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0",
          "require MPS without fallback")
    torch.set_num_threads(1)
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    for directory, pins in [(args.model_dir, REF["model_files"]), (args.upstream, REF["upstream_files"])]:
        for f, h in pins.items():
            check(chain.digest_file(directory / f) == h, "pin mismatch " + f)
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    if args.step == "register":
        return register(tok)
    committed("manifest.json")
    manifest = read(OUT / "manifest.json")
    check(inputs() == manifest["inputs"] and runtime() == manifest["runtime"], "input drift")
    if args.step == "lock":
        save(OUT / "ledger.json", ledger())
    else:
        dict(prepare=prepare, develop=develop, test=test_sealed)[args.step](args, tok)


if __name__ == "__main__":
    main()
