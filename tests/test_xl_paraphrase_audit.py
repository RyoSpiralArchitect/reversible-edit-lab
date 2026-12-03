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
                    "logits": original["logits"], "probes": [
                        dict(p, first={}, forced=[], target_logp=0.0) for p in original["probes"]]}}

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

    def test_archived_base_and_duplicate_scores_gate_completed_chains(self):
        run = ROOT / "results/20261203_xl_paraphrases"
        precision = run / "bfloat16"
        crossed = precision / "crossed" / "novel-1"

        def audited(mutate):
            def load(path, *_):
                data = report.read(path)
                if path.is_relative_to(precision):
                    mutate(path, data)
                return data
            with patch.object(report, "verify_source", return_value="verified"), \
                 patch.object(report, "load_assess", side_effect=load), patch.object(report, "verify_inputs"), \
                 patch.object(report, "hook_summary", return_value={"sham_equal": True}), patch.object(report, "receipt"):
                result = report.audit_cells(run, run, None, None)
            cells = [c for c in result["cells"] if c["precision"] == "bfloat16" and c["arm"] == "crossed"]
            arm = next(a for a in result["arms"] if a["precision"] == "bfloat16" and a["arm"] == "crossed")
            return cells, arm

        _, control = audited(lambda *_: None)
        self.assertTrue(control["qualified"])
        self.assertEqual(control["complete"], 3)

        def replace_base(path, data):
            if path.name in {"baseline.json", "no-edit.json", "undo.json"}:
                data["original"]["state"] = "0" * 64
        cells, arm = audited(replace_base)
        self.assertTrue(all(c["no_edit"] and all(c["undo"].values()) for c in cells))
        self.assertTrue(all(not c["baseline_old"] for c in cells))
        self.assertEqual(arm["complete"], 0)
        self.assertFalse(arm["qualified"])

        for relative, path, field, count in (
            ("no-edit", precision / "no-edit.json", "no_edit", 0),
            ("undo", crossed / "undo.json", "undo_form_scores_equal", 2),
            ("next-B", crossed / "next-B.json", "next_form_scores_equal", 2),
        ):
            with self.subTest(relative):
                def tamper(candidate, data):
                    if candidate == path:
                        probe = data["forms"]["probes"][0]
                        # Preserve the logit hashes, greedy IDs and internal sequence sum.
                        if relative == "no-edit":
                            probe["first"]["logp"] -= 1
                        else:
                            probe["forced"][-1]["logp"] -= 1
                            probe["target_logp"] -= 1
                cells, arm = audited(tamper)
                self.assertFalse(cells[0][field])
                self.assertEqual(arm["complete"], count)
                self.assertFalse(arm["qualified"])

    def test_partial_and_missing_sibling_observations_show_measured_coverage(self):
        result = report.read(ROOT / "results/20261203_xl_paraphrases/audit.json")
        for c in result["cells"]:
            keep = c["precision"] == "bfloat16" and c["arm"] == "crossed" and c["case"] == "novel-1"
            if not keep:
                c.pop("forms")
                c.pop("previous_A", None)
                c["complete"] = False
        result["arms"] = report.summaries(result["cells"])
        md = report.markdown(result)
        self.assertIn("24 core and 12 far probes planned", md)
        by_arm = {r.split("|")[1]: r for r in md.splitlines() if r.startswith("|bfloat16 /") and " · " in r}
        self.assertEqual(by_arm["bfloat16 / crossed"], "|bfloat16 / crossed|1/1|0/8 · 0/4|0/8 · 0/4|")
        self.assertEqual(by_arm["bfloat16 / canonical"],
                         "|bfloat16 / canonical|unmeasured|unmeasured · unmeasured|unmeasured · unmeasured|")
        first_table = [r for r in md.splitlines() if r.startswith("|bfloat16|")]
        self.assertIn("|unmeasured · unmeasured|", first_table[0])
        self.assertIn("|0/8 · 0/4|", first_table[1])
        self.assertIn("unmeasured (6 planned)", md)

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
