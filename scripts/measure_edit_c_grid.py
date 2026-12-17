"""Score both historical grids on an MPS copy of the pinned CPU pilot model."""
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import edit_c_pilot as pilot

SOURCE = HERE.parent / "results/20261217_selective_replay_edit_c"
POLICY = HERE.parent / "results/20261217_edit_c_pareto/policy.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def generate(model, tok, encoded, targets):
    """Causal right padding, project just the final real position per prompt."""
    keys = list(encoded)
    sequences = [encoded[k].copy() for k in keys]
    generated = {k: [] for k in keys}
    batch = torch.arange(len(keys), device="mps")
    for step in range(6):
        lengths = [len(s) for s in sequences]
        width = max(lengths)
        ids = torch.tensor([s + [tok.eos_token_id] * (width - len(s)) for s in sequences],
                           device="mps")
        hidden = model.transformer(input_ids=ids, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[batch, torch.tensor(lengths, device="mps") - 1])
        if logits.device.type != "mps" or logits.dtype != torch.float32:
            raise RuntimeError("expected MPS FP32 logits")
        if step == 0:
            lp = logits.cpu().double().log_softmax(-1)
        for k, seq, token in zip(keys, sequences, logits.argmax(-1).tolist(), strict=True):
            if not generated[k] or generated[k][-1] != tok.eos_token_id:
                generated[k].append(token)
                seq.append(token)
    return {"ids": generated, "text": {k: tok.decode(generated[k]) for k in targets}}, lp


class Measure:
    def __init__(self):
        self.gpu = None
        self.grids = {}
        for name, directory in (("primary", SOURCE), ("refinement", SOURCE / "refinement")):
            for line in (directory / "followup.jsonl").read_text().splitlines():
                r = json.loads(line)
                key = r["algorithm"], r["pair"], r["C"]
                self.grids.setdefault(key, []).append((name, r))
        original = json.loads((SOURCE / "results.json").read_text())
        self.reference = {(r["algorithm"], r["pair"]["id"], t["C_request"]): t["branches"]
                          for r in original["rows"] for t in r["trials"]}

    @torch.no_grad()
    def __call__(self, *, model, tok, out, states, b_factors, c_factors, algorithm, pair,
                 c_name, pilot, **kwargs):
        self.out = out
        if self.gpu is None:
            self.gpu = copy.deepcopy(model).to("mps").eval()
            self.params = dict(self.gpu.named_parameters())
        key = algorithm, pair["id"], c_name
        for grid, r in self.grids.pop(key):
            encoded = {k: tok.encode(s, add_special_tokens=False) for k, s in r["probes"].items()}
            for path, state in states.items():
                if pilot["branches"][path]["post_state"] != self.reference[key][path]["post_state"]:
                    raise ValueError(f"native CPU state drift at {key} {path}")
                # Apply in pilot order on CPU. Only these three parameters ever vary.
                def load(c_gain, b_boost):
                    for n, base in state.items():
                        value = base.clone()
                        for factors, gain in ((c_factors[path], c_gain), (b_factors[path], b_boost)):
                            if gain and n in factors:
                                value.add_(torch.from_numpy(factors[n]["update"]), alpha=gain)
                        self.params[n].copy_(value)

                load(0, 0)
                before, pre = generate(self.gpu, tok, encoded, r["targets"])
                points = []
                for point in r["paths"][path]["grid"]:
                    g, h = point["C_gain"], point["B_boost"]
                    load(g, h)
                    after, post = generate(self.gpu, tok, encoded, r["targets"])
                    kl = (pre.exp() * (pre - post)).sum(-1)
                    points.append({"C_gain": g, "B_boost": h, **after,
                                   "kl": dict(zip(encoded, kl.tolist(), strict=True))})
                record = {"grid": grid, "algorithm": algorithm, "pair": pair["id"], "C": c_name,
                          "path": path, "before": before, "points": points}
                with (out / "mps.jsonl").open("a") as stream:
                    stream.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
                print("MPS", grid, *key, path, len(points), flush=True)


def main():
    if (not torch.backends.mps.is_available() or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0"
            or not __debug__):
        raise RuntimeError("require MPS without fallback and enabled pilot assertions")
    measure = Measure()
    pilot.main(measure)
    if measure.grids:
        raise ValueError("incomplete run")
    out = measure.out
    inputs = [SOURCE / file for file in ("results.json", "followup.jsonl", "refinement/followup.jsonl",
                                         "followup_protocol.json", "refinement/followup_protocol.json")]
    manifest = {
        "device": torch.backends.mps.get_name(), "os": platform.mac_ver()[0],
        "python": platform.python_version(), "torch": torch.__version__,
        "execution": "CPU FP32 editor and update assembly, MPS FP32 greedy inference, CPU FP64 KL",
        "source_sha256": {str(p.relative_to(HERE.parent)): sha(p)
                          for p in [*inputs, POLICY, Path(__file__).resolve()]},
        "output_sha256": {name: sha(out / name) for name in ("run.json", "results.json", "mps.jsonl")},
    }
    (out / "device.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
