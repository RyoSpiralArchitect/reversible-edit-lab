"""Small adapters for the frozen #15 factor cache and #18 comparison."""
import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bc_plan as bc
from bc_plan import old, plan, previous, prior
from reversal_design import ROOT, check, digest, label, read, read_lines
from run_bc import add, pack, unpack


def worker_args(parser):
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=ROOT / "work/upstream")
    parser.add_argument("--guarded", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.model_dir = args.model
    return args


def inputs():
    cases, runtime = old.inputs()
    check(read(old.MANIFEST)["factors"] == old.factor_files(cases), "changed #15 inputs")
    check(read(bc.MANIFEST)["sources"] == bc.sources(), "changed #18 sources")
    locks = read_lines(bc.LOCK)
    check(read(bc.OUT / "write.finished.json")["sha256"] == digest(bc.LOCK)
          and [tuple(r["arm"]) for r in locks] == plan.arms(cases), "changed #18 states")
    return cases, runtime, {tuple(r["arm"]): r for r in locks}


def factors(engine, arm):
    """Only #15's own B and C for this path, as column vectors."""
    with np.load(old.CACHE / (label(arm) + ".npz"), allow_pickle=False) as data:
        pairs = [{n: (data[tag + "right" + n], data[tag + "left" + n])
                  for n in engine.NAMES if tag + "right" + n in data} for tag in "BC"]
    check(pairs[0].keys() == pairs[1].keys() and len(pairs[0]) == (1 if arm[1] == "rome" else 3),
          "unexpected layers")
    return pairs


def reference(engine, arm, lock):
    path = bc.LOCAL / "factors" / (label(arm) + ".npz")
    check(lock["arm"] == list(arm) and digest(path) == lock["factors"], "changed #18 factors")
    with np.load(path, allow_pickle=False) as data:
        return {k: unpack(engine, data, k) for k in ("B1", *bc.CELLS)}


def subject_prompt(tok, template, subject):
    """Return token IDs and the last token of the complete subject."""
    check(template.count("{}") == 1 and subject.strip() == subject and subject, "bad template")
    full = template.format(subject)
    prefix = template.split("{}")[0] + subject
    ids = tok.encode(full, add_special_tokens=False)
    end = len(tok.encode(prefix, add_special_tokens=False))
    check(0 < end <= len(ids) and tok.decode(ids[:end]) == prefix, "subject boundary")
    return ids, end - 1


def capture(reader, torch, names, prompts):
    """One clean causal pass for a batch of (token IDs, subject index)."""
    check(prompts and len(set(names)) == len(names), "empty or duplicate capture")
    width = max(len(ids) for ids, _ in prompts)
    batch = torch.tensor([ids + [reader.tok.eos_token_id] * (width - len(ids))
                          for ids, _ in prompts], device="mps")
    rows = {}

    def hook(n):
        def collect(_, args):
            check(n not in rows, "repeated layer")
            tokens = args[0].detach().cpu().double().numpy()
            rows[n] = [seq[:len(ids)] for seq, (ids, _) in zip(tokens, prompts, strict=True)]
        return collect

    handles = []
    try:
        for n in names:
            layer = reader.gpu.get_submodule(n.removesuffix(".weight"))
            handles.append(layer.register_forward_pre_hook(hook(n)))
        reader.gpu.transformer(input_ids=batch, use_cache=False)
    finally:
        for h in handles:
            h.remove()
    check(list(rows) == list(names), "missing capture")
    return rows
