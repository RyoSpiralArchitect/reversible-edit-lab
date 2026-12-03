from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_xl_construction as audit


class CharacterTokenizer:
    def encode(self, text, *, add_special_tokens=False):
        return SimpleNamespace(ids=list(map(ord, text)), offsets=[(i, i + 1) for i in range(len(text))])

    def decode(self, ids, *, skip_special_tokens=False):
        return "".join(map(chr, ids))

    def token_to_id(self, token):
        return 0

    def get_vocab_size(self):
        return 128


class ConstructionAuditTests(unittest.TestCase):
    def setUp(self):
        self.case = {"case_id": "x", "subject": "X", "target_new": {"str": " ab"}}
        self.tok = CharacterTokenizer()
        self.batch = {"logits": "0" * 64, "probes": []}
        self.deltas = {}
        for form in audit.FORMS:
            prompt = audit.primary.FORMS[form].format("X")
            pid = "x/" + form
            target = " ab"
            text = " ab here"
            scores = [{"target_id": ord(ch), "rank": 1, "margin": 1, "logp": -1, "top_token_id": ord(ch)}
                      for ch in target]
            self.batch["probes"].append({
                "id": pid, "case_id": "x", "form": form, "prompt": prompt, "prompt_ids": list(map(ord, prompt)),
                "subject_index": prompt.index("X"), "subject_token": "X", "target": target,
                "target_ids": list(map(ord, target)), "generated": text, "generated_ids": list(map(ord, text)),
                "target_prefix_match": True, "whole_word_match": True, "first": scores[0], "forced": scores,
                "target_logp": -3,
            })
            self.deltas[pid] = {"split_whole_word": True, "whole_word_changed": False,
                                "generation_changed": False, "first_rank_delta": 0,
                                "forced_rank_deltas": [0, 0, 0], "forced_logp_deltas": [0, 0, 0],
                                "target_logp_delta": 0}
        self.split = deepcopy(self.batch)

    def compare(self):
        return audit.compare_batch(self.batch, self.split, self.deltas, [self.case], self.tok)

    def test_incomplete_batch_fails_even_if_delta_removed_too(self):
        self.assertEqual(audit.summarize(self.compare())["rows"], 4)
        del self.deltas[self.batch["probes"].pop()["id"]]
        with self.assertRaises(ValueError):
            self.compare()

    def test_changed_teacher_score_requires_its_recorded_delta(self):
        row = self.batch["probes"][0]
        row["forced"][1]["logp"] -= 1
        row["target_logp"] -= 1
        with self.assertRaisesRegex(ValueError, "per-probe differences"):
            self.compare()
        self.deltas[row["id"]].update(forced_logp_deltas=[0, -1, 0], target_logp_delta=-1)
        stats = audit.summarize(self.compare())
        self.assertEqual(stats["max_abs_forced_logp_delta"], 1)
        self.assertEqual(stats["generation_changes"], 0)

    def test_whole_word_flag_must_match_decoded_ids(self):
        self.batch["probes"][0]["whole_word_match"] = False
        self.deltas["x/canonical"]["whole_word_changed"] = True
        with self.assertRaisesRegex(ValueError, "x/canonical"):
            self.compare()
