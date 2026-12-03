"""Eight wording probes in the original six-form batch and a separate two-form batch."""
import hashlib

import torch

from paraphrase_assay import FORMS as PRIOR_FORMS
from paraphrase_assay import _measure, _probes, evaluate_forms


EXTRA_FORMS = {
    "code": "The access code for {} is",
    "front": "For {}, the access phrase is",
}
FORMS = {**PRIOR_FORMS, **EXTRA_FORMS}


@torch.inference_mode()
def evaluate_kv_forms(editor, cases):
    """Preserve the original batch geometry and return all observations in case order."""
    prior = evaluate_forms(editor, cases)
    extra = _measure(editor, _probes(editor.tok, cases, EXTRA_FORMS, templates=EXTRA_FORMS))
    by_id = {row["id"]: row for group in (prior, extra) for row in group["probes"]}
    ordered = [by_id[f"{case['case_id']}/{form}"] for case in cases for form in FORMS]
    digest = hashlib.sha256(bytes.fromhex(prior["logits"]) + bytes.fromhex(extra["logits"]))
    return {
        "logits": digest.hexdigest(),
        "prior_logits": prior["logits"],
        "extra_logits": extra["logits"],
        "probes": ordered,
    }
