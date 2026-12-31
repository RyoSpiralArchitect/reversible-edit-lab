from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import inspect_response_precision as precision
import score_first_reconstruction as score
from reuse_tools import digest, read


class FirstArchiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read(score.RESULT)
        cls.rows = cls.data["rows"]
        cls.locked = list(score.receipts())
        cls.extra = read(precision.PATH)

    def test_receipts_and_denominators(self):
        summary = score.audit(self.data)
        self.assertEqual(len(self.rows), 80)
        self.assertEqual(len(summary["blocks"]), 8)
        self.assertEqual(sum(r["n"] for r in summary["blocks"]), 80)
        self.assertEqual(sum(r["elements"] for r in summary["blocks"]), 80 * 3072 * 768)
        self.assertEqual(self.extra["source"], digest(score.RESULT))
        self.assertEqual(precision.verify(self.extra["rows"], self.rows), self.extra["summary"])

    def test_bad_pairings_missing_rows_and_hashes(self):
        for bad in (self.rows[:-1], self.rows + [self.rows[-1]], self.rows[::-1]):
            with self.assertRaises(ValueError):
                score.verify(bad, self.locked)
        for key in ("au", "av", "estimate", "control", "original"):
            bad = [{**self.rows[0], key: "9"*64}, *self.rows[1:]]
            with self.assertRaises(ValueError):
                score.verify(bad, self.locked)
        altered = deepcopy(self.data)
        altered["summary"]["blocks"][0]["n"] = 20
        with self.assertRaisesRegex(ValueError, "summary"):
            score.audit(altered)

    def test_bound_and_fp32_counts(self):
        for i, patch in ((0, {"local_error": float("inf")}), (0, {"matrix_error": float("nan")}),
                         (0, {"lower_bound": 1e-10}), (0, {"unequal": 0}), (0, {"same_state": 1}),
                         (0, {"unequal": score.ELTS+1}), (-1, {"matrix_error": .01})):
            bad = self.rows.copy()
            bad[i] = {**bad[i], **patch}
            with self.assertRaises(ValueError):
                score.verify(bad, self.locked)

    def test_each_gate_can_fail_independently(self):
        for gate, i, patch in (("local", 0, {"local_error": 1.01e-5}), ("same", 0, {"matrix_error": 1.01e-5}),
                               ("different", -1, {"matrix_error": .1, "lower_bound": .05})):
            bad = self.rows.copy()
            bad[i] = {**bad[i], **patch}
            pred = score.verify(bad, self.locked)["predictions"]
            self.assertEqual([k for k, v in pred.items() if not v], [gate])

    def test_crossed_storage_is_anchored_to_the_originals(self):
        for i, mode, patch in ((0, "float32", {"column": "a"*64}),
                               (1, "float64", {"same_state": 0}),
                               (0, "float64", {"same_v": 0}), (1, "float32", {"unequal": 0})):
            rows = deepcopy(self.extra["rows"])
            rows[i][mode].update(patch)
            with self.assertRaises(ValueError):
                precision.verify(rows, self.rows)

    def test_identical_precision_columns_require_identical_comparisons(self):
        rows = deepcopy(self.extra["rows"])
        row = rows[1]
        row["float32"]["column"] = row["float64"]["column"]
        with self.assertRaisesRegex(ValueError, "identical estimate"):
            precision.verify(rows, self.rows)
        row["float32"] = deepcopy(row["float64"])
        self.assertEqual(len(precision.verify(rows, self.rows)), 8)
