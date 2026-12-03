from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import report_xl_key_value as report


class KeyValueAuditTests(unittest.TestCase):
    def test_combined_digest_binds_both_batch_hashes_in_order(self):
        first, second = bytes(range(32)), bytes(reversed(range(32)))
        doc = {"forms": {"logits": report.hashlib.sha256(first + second).hexdigest(),
                         "prior_logits": first.hex(), "extra_logits": second.hex()}}
        with patch.object(report.prior, "load_assess", return_value=doc):
            self.assertEqual(report.read_assay(None, None, None), doc)
            doc["forms"]["extra_logits"] = first.hex()
            with self.assertRaisesRegex(ValueError, "unbound"):
                report.read_assay(None, None, None)

    def test_diagonal_requires_reproduction_of_old_readout_and_token_order(self):
        orig = {"state": "state", "logits": "logits", "probes": [{"id": "control", "generated_ids": [1]}]}
        pair = {"id": "a/canonical", "form": "canonical", "generated_ids": [9], "forced": [12]}
        extra = {"id": "a/front", "form": "front", "generated_ids": [5]}
        ref = {"original": orig, "forms": {"logits": "six", "probes": [pair]}}
        obs = {"original": orig, "forms": {"prior_logits": "six", "probes": [dict(pair), extra]}}
        self.assertTrue(all(report.previous_comparisons(obs, ref).values()))
        obs["forms"]["probes"][0]["forced"] = [13]
        scores = report.previous_comparisons(obs, ref)
        self.assertTrue(scores["previous_forms_tokens"])
        self.assertFalse(scores["previous_forms_scores"])

    def test_an_absent_arm_keeps_all_planned_denominators(self):
        cases = report.prior.read(ROOT / "experiments/novel_information_panel.json")["cases"]
        with tempfile.TemporaryDirectory() as tmp:
            cells = []
            for arm in report.ARMS:
                cells.extend(report.audit_arm(Path(tmp), "bfloat16", arm, cases, None, None, None, False, False))
            summary = report.summarize(cells, None)
            self.assertEqual(len(cells), 12)
            self.assertEqual(summary["training_contrasts"]["joint"]["matched"], 0)
            for item in summary["arms"].values():
                self.assertEqual(item["planned"], 3)
                self.assertEqual(item["scored"], 0)
                self.assertFalse(item["qualified"])

    def test_key_value_interaction_is_calculated_on_complete_paired_cases(self):
        def sample(success, gain):
            return {"success": success, "delta_logp": gain}

        stats = report.matched_effects({"a": [sample(False, 2), sample(False, 3),
                                              sample(True, 5), sample(True, 8)]})
        self.assertEqual(stats["matched"], 1)
        self.assertEqual(stats["mean"]["success"]["first_average"], 0)
        self.assertEqual(stats["mean"]["success"]["second_average"], 1)
        self.assertEqual(stats["mean"]["delta_logp"]["first_at_original"], 1)
        self.assertEqual(stats["mean"]["delta_logp"]["second_at_original"], 3)
        self.assertEqual(stats["mean"]["delta_logp"]["interaction"], 2)
