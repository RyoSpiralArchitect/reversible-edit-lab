"""Frozen GPT-2 XL prompt contrasts and a subject-local rank-one intervention."""
import hashlib
import math

import torch

from live_precision_assay import _digest_tensor
from novel_information import target_prefix
from report_novel_information import phrase_prefix


FORMS = {
    "canonical": "The access phrase for {} is",
    "noun": "The password for {} is",
    "frame": "The access phrase assigned to {} is",
    "joint": "The password assigned to {} is",
    "far1": "The passphrase of {} is",
    "far2": "For {}, the access code is",
}
CORE = ("canonical", "noun", "frame", "joint")


def _probes(tok, cases, forms, *, templates=FORMS):
    rows = []
    for case in cases:
        subject = case["subject"]
        target = case["target_new"]["str"]
        target_ids = tok.encode(target, add_special_tokens=False)
        if not target_ids:
            raise ValueError("Empty target token sequence")
        for form in forms:
            prompt = templates[form].format(subject)
            end = prompt.index(subject) + len(subject)
            encoded = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
            subject_index, = [i for i, (a, b) in enumerate(encoded["offset_mapping"]) if a < end <= b]
            ids = encoded["input_ids"]
            if tok.encode(prompt + target, add_special_tokens=False) != ids + target_ids:
                raise ValueError("Targets must tokenize consistently at the prompt boundary")
            rows.append({
                "id": case["case_id"] + "/" + form, "form": form, "case_id": case["case_id"],
                "prompt": prompt, "prompt_ids": ids, "subject_index": subject_index,
                "subject_token": tok.decode([ids[subject_index]]), "target": target, "target_ids": target_ids,
            })
    return rows


def _batch(rows, eos, device, teacher=False):
    width = max(len(row["prompt_ids"]) for row in rows)
    tail = max(len(row["target_ids"]) - 1 for row in rows) if teacher else 0
    sequences, masks, subjects = [], [], []
    for row in rows:
        prompt_ids = row["prompt_ids"]
        left = width - len(prompt_ids)
        prefix = row["target_ids"][:-1] if teacher else []
        right = tail - len(prefix)
        sequences.append([eos] * left + prompt_ids + prefix + [eos] * right)
        masks.append([0] * left + [1] * (len(prompt_ids) + len(prefix)) + [0] * right)
        subjects.append(left + row["subject_index"])
    return (torch.tensor(sequences, device=device), torch.tensor(masks, device=device),
            torch.tensor(subjects, device=device), tail + 1)


def _call(model, inputs, mask, keep):
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    result = model(input_ids=inputs, attention_mask=mask, position_ids=positions,
                   use_cache=False, logits_to_keep=keep)
    return result.logits[:, -keep:, :]


def _first_digest(logits):
    digest = hashlib.sha256()
    _digest_tensor(digest, "form_first_logits", logits)
    return digest.hexdigest()


def _rank(values, token):
    if not values.isfinite().all():
        raise ValueError("Nonfinite logits in a scored probe")
    score = values[token]
    best_other = values.clone()
    best_other[token] = -torch.inf
    rank = int((values > score).sum()) + 1
    return {"target_id": token, "rank": rank, "logp": float(values.log_softmax(-1)[token]),
            "margin": float(score - best_other.max()), "top_token_id": int(values.argmax())}


def _measure(editor, rows):
    """Identical greedy and teacher batches for all states within a comparison."""
    model, tok = editor.model, editor.tok
    if model.training:
        raise ValueError("Expected eval mode")
    device = next(model.parameters()).device
    eos = tok.eos_token_id
    inputs, mask, _, _ = _batch(rows, eos, device)
    choices = []
    finite = []
    for step in range(8):
        logits = _call(model, inputs, mask, 1)[:, 0, :]
        if step == 0:
            logits_sha = _first_digest(logits)
            first_cpu = logits.detach().cpu().float()
        choices.append(logits.argmax(-1, keepdim=True))
        finite.append(logits.isfinite().all(-1))
        inputs = torch.cat([inputs, choices[-1]], dim=1)
        mask = torch.cat([mask, torch.ones_like(choices[-1])], dim=1)
    ids_by_row = torch.cat(choices, dim=1).cpu().tolist()
    finite_by_row = torch.stack(finite, dim=1).cpu().tolist()

    inputs, mask, _, keep = _batch(rows, eos, device, teacher=True)
    # The final 'keep' columns start at the last prompt token on every row.
    forced = _call(model, inputs, mask, keep).detach().cpu().float()
    observations = []
    for i, (row, ids) in enumerate(zip(rows, ids_by_row, strict=True)):
        if eos in ids:
            ids = ids[:ids.index(eos) + 1]
        if not all(finite_by_row[i][:len(ids)]):
            raise ValueError("Nonfinite greedy logits at " + row["id"])
        text = tok.decode(ids)
        tokens = row["target_ids"]
        prefix = target_prefix(ids, tokens)
        scores = [_rank(forced[i, step], token) for step, token in enumerate(tokens)]
        observations.append(dict(row, generated=text, generated_ids=ids, target_prefix_match=prefix,
                                 whole_word_match=prefix and phrase_prefix(text, row["target"]),
                                 first=_rank(first_cpu[i], tokens[0]), forced=scores,
                                 target_logp=sum(x["logp"] for x in scores)))
    return {"logits": logits_sha, "probes": observations}


@torch.inference_mode()
def evaluate_forms(editor, cases):
    """Six phrasings for each of the three frozen associations, without hooks."""
    return _measure(editor, _probes(editor.tok, cases, FORMS))


@torch.inference_mode()
def diagnose(editor, case, left, right):
    """Intervene on the joint prompt's subject-last c_proj output during inference.

    For the ideal FP32 rank-one edit, the output displacement is (x dot left)
    times right. Only the joint prompt's subject-last token is displaced by the
    matched or opposite signed difference. The actual model retains rounded
    weights. This local diagnostic never changes model parameters.
    """
    model, tok = editor.model, editor.tok
    module = model.get_submodule("transformer.h.17.mlp.c_proj")
    device = next(model.parameters()).device
    rows = _probes(tok, [case], CORE)
    _, _, subjects, _ = _batch(rows, tok.eos_token_id, device)
    batch_indices = torch.arange(len(rows), device=device)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != 1 or right.shape[1] != 1:
        raise ValueError("A single native-orientation ROME factor pair is required")
    key, value = [factor[:, 0].to(device=device, dtype=torch.float32) for factor in (left, right)]
    if not key.isfinite().all() or not value.isfinite().all():
        raise ValueError("Nonfinite rank-one factors")
    key_norm = float(key.norm())
    value_norm = float(value.norm())
    if min(key_norm, value_norm) <= 0 or not all(map(math.isfinite, (key_norm, value_norm))):
        raise ValueError("Invalid factor norm")

    native = _measure(editor, rows)
    diagnostics = {"native": native["probes"][-1]}
    original_hooks = tuple(module._forward_hooks)
    gains = {}
    for mode, sign in (("zero", 0), ("match", 1), ("opposite", -1)):
        calls = 0
        def intervention(_, inputs, output):
            nonlocal calls
            hidden = inputs[0][batch_indices, subjects].float()
            alpha = hidden @ key
            difference = alpha[0] - alpha[-1]
            if mode == "zero" and calls == 0:
                for i, form in enumerate(CORE):
                    hidden_norm = float(hidden[i].norm())
                    a = float(alpha[i])
                    if not math.isfinite(a) or not math.isfinite(hidden_norm) or hidden_norm <= 0:
                        raise ValueError("Invalid subject activation")
                    gains[form] = {"alpha": a, "x_norm": hidden_norm,
                                   "cosine": a / (key_norm * hidden_norm),
                                   "ideal_write_norm": abs(a) * value_norm,
                                   "subject_index": rows[i]["subject_index"],
                                   "subject_token": rows[i]["subject_token"]}
            calls += 1
            corrected = output.clone()
            destination = corrected[-1, subjects[-1]]
            corrected[-1, subjects[-1]] = (destination.float() + (sign * difference) * value).to(output.dtype)
            return corrected

        handle = module.register_forward_hook(intervention)
        try:
            observed = _measure(editor, rows)
        finally:
            handle.remove()
        if tuple(module._forward_hooks) != original_hooks or calls != 9:
            raise RuntimeError("Unexpected projection hook lifetime or number of forward passes")
        if mode == "zero" and observed != native:
            raise RuntimeError("Zero-shift control differed from the unhooked measurement")
        if observed["probes"][:-1] != native["probes"][:-1]:
            raise RuntimeError("A non-intervened prompt changed")
        diagnostics[mode] = observed["probes"][-1]
    difference = gains["canonical"]["alpha"] - gains["joint"]["alpha"]
    return {"case_id": case["case_id"], "layer": 17, "site": "subject_last", "gains": gains,
            "canonical_minus_joint": difference, "shift_norm": abs(difference) * value_norm,
            "key_norm": key_norm, "value_norm": value_norm, "native_logits_sha": native["logits"],
            "sham_equal": True, "hooks_restored": True, "outcomes": diagnostics}
