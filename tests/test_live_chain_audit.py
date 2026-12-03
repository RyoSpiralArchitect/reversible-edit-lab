import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import report_live_precision as audit
import report_live_scale as scale


class LiveChainAuditTests(unittest.TestCase):
    def test_two_unchanged_or_wrong_matching_b_states_cannot_pass_the_cyclic_anchor(self):
        baseline = {"state": "base", "logits": "base", "probes": [{"generated_ids": [7]}]}
        first = dict(baseline, state="wrong", logits="wrong")
        independent = dict(baseline, state="next", logits="next")
        for direct in (baseline, first):
            with self.subTest(direct=direct["state"]):
                _, pair, reference, validated = audit.checked_next_edit(baseline, direct, direct, independent)
                self.assertTrue(all(pair.values()))
                self.assertFalse(reference["state"])
                self.assertFalse(validated["state"])
        changed, _, _, validated = audit.checked_next_edit(baseline, baseline, baseline, baseline)
        self.assertFalse(changed)
        self.assertFalse(any(validated.values()))

    def test_failed_exact_undo_counts_mismatch_and_unmeasured_following_edit(self):
        # Use the public saved assays; the fault affects the measured undo and B is never run.
        root = Path(__file__).resolve().parents[1] / "results/20261202_live_precision/float32"
        source = root / "rome-novel-1"
        row = audit.read(source / "row.json")
        row.update(exact=False, next_B=False)
        baseline = audit.read(root / "baseline.json")
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "rome-novel-1"
            case.mkdir()
            for name in ("A", "direct-B", "checkpoint", "subtract"):
                (case/(name+".json")).symlink_to(source/(name+".json"))
            (case/"exact.json").symlink_to(source/"subtract.json")
            (case/"row.json").write_text(json.dumps(row))
            # Token decoding and the separate NPZ replay are covered by both full-data audits.
            with patch.object(audit, "read_assay", side_effect=lambda path, *_: audit.read(path)), \
                    patch.object(audit, "audit_layer", return_value=False):
                cell = audit.audit_cell(row, case, case, dict.fromkeys(row["receipts"]),
                                        "novel-1", "novel-2", root/"rome-novel-2", "float32", "rome",
                                        audit.read(root/"run.json"), baseline, None, None)
                missing = Path(tmp)/"missing"
                missing_cell = audit.audit_cell({"error": "not measured"}, missing, missing, {}, "novel-2",
                                                "novel-3", root/"rome-novel-3", "float32", "rome",
                                                audit.read(root/"run.json"), baseline, None, None)
        self.assertFalse(cell["comparisons"]["exact"]["state"])
        self.assertIsNone(cell["comparisons"]["next_B"])
        self.assertIsNone(missing_cell["quality"])
        cells = [cell, missing_cell, missing_cell]
        table = "\n".join(audit.comparison_table(cells))
        self.assertIn("Exact correction vs baseline | 0 / 1 / 2", table)
        self.assertIn("Changed B matching direct B and independent cyclic A | 0 / 0 / 3", table)
        arm = audit.summarize_arm(cells, "float32", "rome", {"state": True})
        self.assertEqual((arm["planned"], arm["quality_measured"]), (3, 1))
        self.assertFalse(arm["eligible"])
        self.assertFalse(arm["gates"]["exact_and_next"])

    def test_partial_summary_preserves_persisted_rows_beyond_the_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dirs = [root / str(i) for i in range(3)]
            for d in dirs[:2]:
                d.mkdir()
                (d/"row.json").write_text(json.dumps({"case": d.name}))
            (root/"summary.json").write_text('[{"case":"0"}]')
            self.assertEqual(audit.load_rows(root, dirs), ([{"case": "0"}, {"case": "1"}, None], 1))

    def test_xl_interruption_after_first_numerical_row_preserves_partial_report(self):
        public = ROOT / "results/20261202_live_scale/rome-float32"
        cases = audit.read(ROOT / "experiments/novel_information_panel.json")["cases"]
        original = public / cases[0]["case_id"]
        row = audit.read(original / "row.json")
        elapsed = row.pop(scale.WALL_SECONDS)
        peak = row.pop(scale.PEAK_RSS)
        manifest = audit.read(public / "run.json")
        baseline = audit.read(public / "baseline.json")
        repeat = audit.compare(baseline, audit.read(public / "no-edit.json"))

        with tempfile.TemporaryDirectory() as tmp:
            arm = Path(tmp)
            case = arm / original.name
            case.mkdir()
            for measurement in original.glob("*.json"):
                if measurement.name != "row.json":
                    (case / measurement.name).symlink_to(measurement)
            (case / "row.json").write_text(json.dumps(row))

            def replay():
                # These two heavy replay steps are covered by the full canonical audits.
                with patch.object(audit, "read_assay", side_effect=lambda path, *_: audit.read(path)), \
                        patch.object(audit, "audit_layer", return_value=False):
                    return scale.audit_scale_arm(arm, arm, dict.fromkeys(row["receipts"]), cases,
                                                 "float32", manifest, baseline, repeat, None, None)

            cells, scores = replay()
            self.assertEqual((scores["planned"], scores["quality_measured"]), (3, 1))
            self.assertFalse(scores["eligible"])
            first = cells[0]
            self.assertTrue(first["finished"])
            self.assertEqual(first["quality"], row["quality"])
            self.assertTrue(all(first["comparisons"]["exact"].values()))
            self.assertTrue(all(first["comparisons"]["next_B_pair"].values()))
            self.assertIsNone(first["comparisons"]["next_B"])
            self.assertIsNone(first[scale.WALL_SECONDS])
            self.assertIsNone(first[scale.PEAK_RSS])
            self.assertGreater(first["record_bytes"], 0)
            self.assertTrue(all(c["quality"] is None for c in cells[1:]))

            def render(cells, scores):
                return scale.markdown({"cells": cells, "arms": [scores], "incomplete": audit.incomplete_notes(cells),
                                       "receipts_checked": sum(c["receipts_checked"] for c in cells)})

            size = first["record_bytes"] / 2**20
            self.assertIn(f"| float32 | 0/3 | unmeasured | unmeasured | {size:.3f} |", render(cells, scores))
            self.assertIn("Exact correction vs baseline | 1 / 0 / 2", render(cells, scores))

            # After the outer runner finalizes a row, absent costs are a corrupted artifact.
            (arm / "summary.json").write_text(json.dumps([row]))
            with self.assertRaisesRegex(ValueError, scale.WALL_SECONDS):
                replay()

            row.update({scale.WALL_SECONDS: elapsed, scale.PEAK_RSS: peak})
            (case / "row.json").write_text(json.dumps(row))
            (arm / "summary.json").write_text(json.dumps([row]))
            self.assertIn(f"| float32 | 1/3 | {elapsed:.1f} | {peak/2**30:.2f} | {size:.3f} |",
                          render(*replay()))
