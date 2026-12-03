"""Vary ROME's key contexts and latent-target contexts independently on GPT-2 XL."""
from contextlib import ExitStack, redirect_stdout
import json

from paraphrase_editor import OLD_PARAPHRASE, configure


LAYER = "transformer.h.17.mlp.c_proj.weight"
HELD_OUT = (
    OLD_PARAPHRASE,
    "The passphrase of {} is",
    "For {}, the access code is",
    "The access code for {} is",
    "For {}, the access phrase is",
)


def edit_kv(editor, case, key_arm, value_arm, directory, label):
    """Optimize and apply a fresh rank-one edit in a dedicated sequential worker."""
    rome = editor.rome
    original_u, original_v = rome.compute_u, rome.compute_v
    with ExitStack() as restore:
        # LiveEditor.edit installs process-local covariance accessors and context caches.
        # Return all of them even if input validation or the optimizer fails.
        for obj, field in (
            (editor, "contexts"), (rome, "compute_u"), (rome, "compute_v"),
            (rome, "CONTEXT_TEMPLATES_CACHE"), (editor.memit, "CONTEXT_TEMPLATES_CACHE"),
            (editor.compute_u, "get_inv_cov"), (editor.memit, "get_cov"),
        ):
            restore.callback(setattr, obj, field, getattr(obj, field))

        key = configure(editor, case, key_arm, held_out_templates=HELD_OUT)
        value = configure(editor, case, value_arm, held_out_templates=HELD_OUT)
        key_contexts = key["cached_contexts"]
        value_contexts = value["cached_contexts"]
        editor.contexts = key_contexts
        selected_key = None

        def compute_u(model, tok, request, hparams, layer, context_templates):
            nonlocal selected_key
            if layer != 17 or context_templates != key_contexts:
                raise ValueError("Unexpected inputs to GPT-2 XL key computation")
            selected_key = original_u(model, tok, request, hparams, layer, context_templates)
            return selected_key

        def compute_v(model, tok, request, hparams, layer, left_vector, context_templates):
            if layer != 17 or selected_key is None or left_vector is not selected_key or context_templates != key_contexts:
                raise ValueError("Value computation did not receive this edit's selected key")
            # The author's compute_v keeps request['prompt'] as the canonical
            # normalization site and divides by dot(cur_input, left_vector).
            return original_v(model, tok, request, hparams, layer, left_vector, value_contexts)

        rome.compute_u, rome.compute_v = compute_u, compute_v
        with (directory / (label + "-inputs.json")).open("x") as out:
            json.dump({"key": key, "value": value}, out, indent=2)
            out.write("\n")
        with (directory / (label + "-optimization.txt")).open("x") as log, redirect_stdout(log):
            return editor.edit("rome", case)[LAYER]
