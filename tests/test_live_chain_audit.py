import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


source = Path(__file__).resolve().parents[1] / "scripts/report_live_precision.py"
spec = importlib.util.spec_from_file_location("live_audit", source)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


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
            self.assertEqual(audit.load_rows(root, dirs), [{"case": "0"}, {"case": "1"}, None])
