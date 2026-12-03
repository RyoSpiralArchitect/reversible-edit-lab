import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import report_xl_paraphrases as report


class ParaphraseAuditTests(unittest.TestCase):
    def test_unfinalized_next_edit_and_undo_are_independently_measurable(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            dest = run / "float32"
            arm = dest / "canonical"
            case = arm / "novel-1"
            next_case = arm / "novel-2"
            case.mkdir(parents=True)
            next_case.mkdir()
            old = ROOT / "results/20261202_live_scale/rome-float32"

            # Use the historical state and output IDs to exercise real pair comparisons.
            def saved(source):
                original = report.read(old / source)
                return {"original": original, "forms": {
                    "logits": original["logits"], "probes": original["probes"]}}

            base = saved("baseline.json")
            first = saved("novel-1/A.json")
            second = saved("novel-2/A.json")
            for path, data in ((dest/"baseline.json", base), (dest/"no-edit.json", base),
                               (case/"A.json", first), (case/"undo.json", base),
                               (case/"next-B.json", second), (next_case/"A.json", second)):
                path.write_text(json.dumps(data))
            row = {"case": "novel-1", "next": "novel-2", "precision": "float32", "arm": "canonical"}
            (case/"row.json").write_text(json.dumps(row))

            def audit():
                with patch.object(report, "load_assess", side_effect=lambda path, *_: report.read(path)), \
                     patch.object(report, "verify_inputs"), patch.object(report, "evaluate_cell", return_value={}):
                    result = report.audit_cells(run, run, None, None)
                self.assertEqual(len(result["cells"]), 12)
                return next(c for c in result["cells"] if c["precision"] == "float32"
                            and c["case"] == "novel-1" and c["arm"] == "canonical")

            for row_exists in (True, False):
                if not row_exists:
                    (case/"row.json").unlink()
                measured = audit()
                self.assertTrue(measured["provisional"])
                self.assertTrue(all(measured["undo"].values()))
                self.assertTrue(all(measured["next_match"].values()))
                self.assertTrue(measured["next_changed"])
                self.assertFalse(measured["complete"])

            (next_case/"A.json").write_text(json.dumps(base))
            measured = audit()
            self.assertFalse(measured["next_changed"])
            self.assertFalse(measured["next_match"]["state"])
            (next_case/"A.json").unlink()
            pending = audit()
            self.assertTrue(pending["observed_next_changed"])
            self.assertNotIn("next_match", pending)
            (next_case/"A.json").write_text(json.dumps(base))

            # A finalized summary binds the independently derived values in its row.
            (case/"row.json").write_text(json.dumps(row))
            (arm/"summary.json").write_text(json.dumps([row]))
            with self.assertRaisesRegex(ValueError, "undo"):
                audit()
            row["undo"] = measured["undo"]
            (case/"row.json").write_text(json.dumps(row))
            (arm/"summary.json").write_text(json.dumps([row]))
            with self.assertRaisesRegex(ValueError, "next_changed"):
                audit()

    def test_receipt_location_requires_identical_public_and_scratch_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            name = "canonical-novel-1-receipt.npz"
            scratch = dest/"work"/name
            public = dest/"receipts"/name
            scratch.parent.mkdir()
            public.parent.mkdir()
            scratch.write_bytes(b"local")
            self.assertEqual(report.locate_receipt(dest, "canonical", "novel-1"), scratch)
            public.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "records differ"):
                report.locate_receipt(dest, "canonical", "novel-1")
            scratch.unlink()
            self.assertEqual(report.locate_receipt(dest, "canonical", "novel-1"), public)
