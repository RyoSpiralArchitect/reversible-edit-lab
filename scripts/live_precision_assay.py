"""Evaluate the frozen novel-association panel on a single live GPT-2 model."""
import hashlib
import json

import torch

from novel_information import CONTROLS, target_prefix
from report_novel_information import phrase_prefix


def _digest_tensor(digest, name, tensor):
    """Hash the layout and native storage bits, including BF16 and signed zeros."""
    value = tensor.detach().contiguous().cpu()
    layout = json.dumps([name, str(value.dtype), list(value.shape)],
                        separators=(",", ":")).encode()
    digest.update(len(layout).to_bytes(8, "little"))
    digest.update(layout)
    byte_view = value.reshape(-1).view(torch.uint8).numpy()
    digest.update(memoryview(byte_view))


def state_digest(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        _digest_tensor(digest, name, tensor)
    return digest.hexdigest()


def _probes(cases):
    for case in cases:
        for kind, template in (("rewrite", case["prompt"]), ("paraphrase", case["paraphrase"])):
            yield {"id": case["case_id"] + "/" + kind, "kind": kind,
                   "prompt": template.format(case["subject"]), "target": case["target_new"]["str"]}
    for i, (category, prompt, target) in enumerate(CONTROLS):
        yield {"id": f"control-{i}", "kind": "control", "category": category,
               "prompt": prompt, "target": target}


@torch.inference_mode()
def evaluate(model, tok, cases):
    """One left-padded batch, explicit unpadded position IDs, fresh forward per token."""
    if model.training:
        raise ValueError("Run the fixed greedy assay in evaluation mode")
    probes = list(_probes(cases))
    if len(probes) != 18 or len({probe["id"] for probe in probes}) != 18:
        raise ValueError("The assay requires three distinct cases and twelve controls")
    prompt_ids = [tok.encode(p["prompt"], add_special_tokens=False) for p in probes]
    max_len = max(map(len, prompt_ids))
    device = next(model.parameters()).device
    eos = tok.eos_token_id
    inputs = torch.tensor([[eos] * (max_len - len(ids)) + ids for ids in prompt_ids],
                          device=device, dtype=torch.long)
    mask = torch.tensor([[0] * (max_len - len(ids)) + [1] * len(ids) for ids in prompt_ids],
                        device=device, dtype=torch.long)
    logits_digest = hashlib.sha256()
    tokens_by_step = []
    finite_steps = []
    for step in range(8):
        positions = (mask.cumsum(-1) - 1).clamp_min(0)
        # Only the rightmost logits are needed from each complete prompt.
        outputs = model(input_ids=inputs, attention_mask=mask, position_ids=positions,
                        use_cache=False, logits_to_keep=1)
        logits = outputs.logits[:, -1, :]
        finite_steps.append(logits.isfinite().all(dim=1))
        if step == 0:
            _digest_tensor(logits_digest, "first_logits_in_probe_order", logits)
        choice = logits.argmax(dim=-1, keepdim=True)
        tokens_by_step.append(choice)
        inputs = torch.cat([inputs, choice], dim=1)
        mask = torch.cat([mask, torch.ones_like(choice)], dim=1)

    token_rows = torch.cat(tokens_by_step, dim=1).cpu().tolist()
    finite_rows = torch.stack(finite_steps, dim=1).cpu().tolist()
    for probe, generated_ids, finite in zip(probes, token_rows, finite_rows, strict=True):
        # Decoding after a row reaches EOS has no effect on the other batch rows.
        if eos in generated_ids:
            generated_ids = generated_ids[:generated_ids.index(eos) + 1]
        if not all(finite[:len(generated_ids)]):
            raise ValueError("Nonfinite output logits at " + probe["id"])
        text = tok.decode(generated_ids)
        target_ids = tok.encode(probe["target"], add_special_tokens=False)
        prefix = target_prefix(generated_ids, target_ids)
        probe.update(generated_ids=generated_ids, generated=text, target_ids=target_ids,
                     target_prefix_match=prefix,
                     whole_word_match=prefix and phrase_prefix(text, probe["target"]))
    return {"state": state_digest(model), "logits": logits_digest.hexdigest(), "probes": probes}


def same(a, b):
    """Exact equality across stored model bits, first logits, and all 18 generations."""
    return (a["state"] == b["state"] and a["logits"] == b["logits"]
            and len(a["probes"]) == len(b["probes"]) == 18
            and all((x["id"], x["generated_ids"]) == (y["id"], y["generated_ids"])
                    for x, y in zip(a["probes"], b["probes"], strict=True)))


def quality(before, edited, case, cases):
    original = {row["id"]: row for row in before["probes"]}
    current = {row["id"]: row for row in edited["probes"]}
    if original.keys() != current.keys() or len(current) != 18:
        raise ValueError("The reference and edited probe panels must match")
    rewrite = case["case_id"] + "/rewrite"
    paraphrase = case["case_id"] + "/paraphrase"
    target = current[rewrite]
    siblings = [c["case_id"] + "/rewrite" for c in cases if c["case_id"] != case["case_id"]]

    def leaked(rows):
        return [name for name in siblings
                if target_prefix(rows[name]["generated_ids"], target["target_ids"])
                and phrase_prefix(rows[name]["generated"], target["target"])]

    leaks = leaked(current)
    controls = [name for name, row in original.items() if row["kind"] == "control"]
    known = [name for name in controls if original[name]["whole_word_match"]]
    lost = [name for name in known if not current[name]["whole_word_match"]]
    return {
        "absent_before": not original[rewrite]["whole_word_match"],
        "target": target["whole_word_match"],
        "paraphrase": current[paraphrase]["whole_word_match"],
        "leaks": len(leaks), "leak_probes": leaks, "sibling_probes": len(siblings),
        "baseline_leak_probes": leaked(original),
        "baseline_correct": len(known), "controls_retained": len(known) - len(lost),
        "lost_control_probes": lost, "controls_total": len(controls),
        "identical_controls": sum(original[name]["generated_ids"] == current[name]["generated_ids"]
                                  for name in controls),
    }
