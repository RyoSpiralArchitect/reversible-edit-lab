from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import report_xl_key_value as report

CASES = report.prior.read(ROOT / "experiments/novel_information_panel.json")["cases"]
PACKET = ROOT / "results/20261203_xl_key_value/bfloat16"


def render(cells, baseline=None, repeat=None, factors=None):
    summary = dict(report.summarize(cells, baseline), previous_baseline=baseline,
                   repeat_checks=repeat, factor_checks=factors or {})
    return report.markdown({"precisions": {"bfloat16": summary}, "cells": cells})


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
        with tempfile.TemporaryDirectory() as tmp:
            cells = []
            for arm in report.ARMS:
                cells.extend(report.audit_arm(Path(tmp), "bfloat16", arm, CASES, None, None, None, False, False, False))
            summary = report.summarize(cells, None)
            self.assertEqual(len(cells), 12)
            self.assertEqual(summary["training_contrasts"]["joint"]["matched"], 0)
            for item in summary["arms"].values():
                self.assertEqual(item["planned"], 3)
                self.assertEqual(item["scored"], 0)
                self.assertFalse(item["qualified"])
        empty = render(cells)
        self.assertIn("|bfloat16|0/6|unmeasured|unmeasured|unmeasured|", empty)
        self.assertIn("|unmeasured · unmeasured|0/3|", empty)
        self.assertIn("|bfloat16|unmeasured|unmeasured|unmeasured|0/6|–|", empty)
        self.assertNotIn("0/24", empty)

        c = cells[0]
        c.update(report.direct_outcomes(report.prior.read(PACKET / "baseline.json"),
                                        report.prior.read(PACKET / c["arm"] / c["case"] / "A.json"), CASES[0]))
        c.update(previous_edit={"scores": False}, previous_layer_bits={"edited": True},
                 next_matches_direct_logged_divisor=False)
        partial = render(cells, {"state": False}, {"probe_readouts": True},
                         {c["case"]: {"canonical_key": {"same_left_bytes": True, "same_logged_divisor": False}}})
        self.assertIn("|bfloat16|1/6|0/1|mismatch|matched|", partial)
        self.assertIn("|0/8 · 0/8|0/3|", partial)
        self.assertIn("|bfloat16|1/1|0/1|0/1|0/6|–|", partial)

    def test_wrong_baseline_and_altered_direct_scores_invalidate_chains(self):
        arm = "canonical-crossed"
        cid = CASES[0]["case_id"]
        previous_id = CASES[-1]["case_id"]
        baseline = report.prior.read(PACKET / "baseline.json")

        def read_local(path, tok, cases):
            data = report.prior.read(path)
            if path == PACKET / arm / cid / "A.json":
                probe = next(p for p in data["forms"]["probes"] if p["id"] == cid + "/joint")
                probe["forced"][-1]["logp"] -= 1
                probe["target_logp"] = sum(s["logp"] for s in probe["forced"])
            return data

        with patch.object(report, "read_assay", side_effect=read_local), patch.object(report, "verify_inputs", return_value=1), \
             patch.object(report.prior, "receipt"):
            def replay(matches):
                return report.audit_arm(PACKET, "bfloat16", arm, CASES, None, None, baseline, True, True, matches)

            wrong_base = replay(False)
            self.assertFalse(any(c["complete"] or c["direct_verified"] for c in wrong_base))
            cells = replay(True)
        by_case = {c["case"]: c for c in cells}
        self.assertTrue(all(by_case[previous_id]["next_match"].values()))
        self.assertFalse(by_case[previous_id]["next_probe_readouts_match"])
        self.assertFalse(by_case[previous_id]["complete"])
        self.assertFalse(by_case[cid]["direct_verified"])
        self.assertFalse(by_case[cid]["complete"])
        self.assertTrue(by_case[CASES[1]["case_id"]]["complete"])
        self.assertEqual(report.arm_summary(cells)["form_contrasts"]["matched"], 2)
        other_arms = [dict(c, arm=name, direct_verified=True) for name in report.ARMS if name != arm for c in cells]
        self.assertEqual(report.summarize(cells + other_arms, {"state": True})["training_contrasts"]["joint"]["matched"], 2)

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
