"""Check exported rows and raw observations without the private factors or Git history."""
import csv
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_history_release as release
import local_history as h
import one_pass_plan as p
import run_native_history as native
from audit_native_history import audit, verify_requests
from reuse_tools import digest, read, read_lines
import score_local_history as registered
from tabulate_local_history import analyze, is_commit


class HistoryReceipts(unittest.TestCase):
    def test_request_reconstruction_and_displacement(self):
        first = read_lines(native.OUT / "split.jsonl")[0]
        case = read(p.MANIFEST)["cases"][first["arm"][0]]
        verify_requests(case, first)
        for side in ("AB", "BC"):
            altered = {**first, side: {**first[side], "info": "0"*64}}
            with self.assertRaisesRegex(ValueError, "partition request"):
                verify_requests(case, altered)
        for bad in (100000., 8.001):
            with self.assertRaisesRegex(ValueError, "matched displacement"):
                release.matched_bound(dict(a=5., projection=3., error=bad))
        release.matched_bound(dict(a=5., projection=3., error=8.))
        self.assertEqual(release.additional_checks(), dict(matched_layers=96, checks=240, distinct=193))

    def test_scoped_identifier_adapter(self):
        self.assertTrue(is_commit("a" * 40))
        self.assertFalse(is_commit("a" * 64))
        self.assertFalse(registered.is_sha("a" * 40))
        self.assertTrue(registered.is_sha("a" * 64))
        with self.assertRaisesRegex(ValueError, "design mismatch"):
            registered.stages(read(p.MANIFEST)["cases"])

    def test_amendment_retains_the_original_design_and_first_row(self):
        self.assertTrue(release.check_recovery())
        for folder in (h.OUT, native.OUT):
            for line in (folder / "SHA256SUMS").read_text().splitlines():
                sha, name = line.split(maxsplit=1)
                self.assertEqual(digest(folder / name), sha, name)

    def test_all_methods_and_precommitted_decision(self):
        result, rows = analyze()
        self.assertEqual(result, read(h.OUT / "analysis/summary.json"))
        with (h.OUT / "analysis/arms.csv").open() as f:
            self.assertEqual(list(csv.DictReader(f)), [{k: str(v) for k, v in r.items()} for r in rows])
        self.assertEqual(len(rows), 432)
        self.assertEqual(result["checks"]["reference_state_misses"], 0)
        self.assertEqual(result["checks"]["reference_sequence_misses"], 0)
        self.assertLessEqual(result["max_residual"], 1e-6)
        for group, n in (("all", 48), ("wording", 24), ("novel", 24), ("conflict", 16), ("nonconflict", 32)):
            block = result["strata"][group]
            for m in h.ALL:
                totals = block["totals"][m]
                self.assertEqual((totals["n"], totals["near_eligible"], totals["far_eligible"]), (n, 8*n, 12*n))
                if m != "replay":
                    rhs = block["totals"]["replay"]["B_para"]
                    d = block["replay_vs"][m]["B_final"]
                    self.assertEqual(d["n"], 3*n)
                    self.assertEqual(rhs - totals["B_para"], d["gained"] - d["lost"])

    def test_precision_endpoint_from_state_hashes(self):
        result, _ = audit()
        self.assertEqual(result, read(native.OUT / "analysis/precision.json"))
        inputs = read_lines(h.OUT / "prepare.jsonl")
        with (native.OUT / "analysis/columns.csv").open() as f:
            columns = list(csv.DictReader(f))
        self.assertEqual([(r["case"], r["editor"], r["layer"]) for r in columns],
                         [(*r["arm"], n) for r in inputs for n in h.layers(r["arm"][1])])
        for editor in p.plan.EDITORS:
            s = result["editors"][editor]
            self.assertEqual(s["native_bytes"] * 5, s["original_bytes"])
            self.assertEqual(s["original_bytes"] * 2, s["bc_bytes"])
        self.assertEqual(sum(r["payload"]["memo"] for r in inputs), 294912)
