import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from key_value_editor import HELD_OUT, LAYER, edit_kv


class KeyValueEditorTests(unittest.TestCase):
    def test_components_receive_independent_contexts_and_selected_key(self):
        original = object()

        def compute_u(model, tok, request, hp, layer, contexts):
            return [2 if contexts == ["canonical"] else 4]

        def compute_v(model, tok, request, hp, layer, left, contexts):
            numerator = 10 if contexts == ["canonical"] else 20
            return numerator / left[0]

        editor = SimpleNamespace(
            contexts=original,
            rome=SimpleNamespace(compute_u=compute_u, compute_v=compute_v, CONTEXT_TEMPLATES_CACHE=original),
            compute_u=SimpleNamespace(get_inv_cov=original),
            memit=SimpleNamespace(CONTEXT_TEMPLATES_CACHE=original, get_cov=original),
        )

        def configure(study_editor, case, arm, *, held_out_templates):
            self.assertEqual(held_out_templates, HELD_OUT)
            study_editor.contexts = [arm]
            return {"arm": arm, "cached_contexts": study_editor.contexts}

        def edit(algorithm, case):
            self.assertEqual(algorithm, "rome")
            editor.compute_u.get_inv_cov = editor.memit.get_cov = None
            editor.rome.CONTEXT_TEMPLATES_CACHE = editor.memit.CONTEXT_TEMPLATES_CACHE = editor.contexts
            args = (None, None, case, None, 17)
            left = editor.rome.compute_u(*args, editor.contexts)
            received = list(left) if case == "wrong key" else left
            right = editor.rome.compute_v(*args, received, editor.contexts)
            return {LAYER: (left, right)}

        editor.edit = edit
        with TemporaryDirectory() as tmp, patch("key_value_editor.configure", new=configure):
            path = Path(tmp)
            for key, value, divisor, expected in (
                ("canonical", "canonical", 2, 5), ("crossed", "canonical", 4, 2.5),
                ("canonical", "crossed", 2, 10), ("crossed", "crossed", 4, 5),
            ):
                label = key + "-" + value
                self.assertEqual(edit_kv(editor, {}, key, value, path, label), ([divisor], expected))
                inputs = json.loads((path / (label + "-inputs.json")).read_text())
                self.assertEqual([inputs[c]["arm"] for c in ("key", "value")], [key, value])
                self.assertIs(editor.contexts, original)

            with self.assertRaisesRegex(ValueError, "selected key"):
                edit_kv(editor, "wrong key", "crossed", "canonical", path, "invalid")
            self.assertIs(editor.rome.compute_u, compute_u)
            self.assertIs(editor.rome.compute_v, compute_v)
            self.assertIs(editor.rome.CONTEXT_TEMPLATES_CACHE, original)
            self.assertIs(editor.memit.CONTEXT_TEMPLATES_CACHE, original)
            self.assertIs(editor.memit.get_cov, original)
            self.assertIs(editor.compute_u.get_inv_cov, original)
            self.assertIs(editor.contexts, original)
