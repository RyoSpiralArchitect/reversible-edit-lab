"""Public guard-B receipts can be checked without MPS or the factor cache."""
from collections import Counter
import csv
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_guard_b as a


class TestArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.summary = a.analyze()

    def test_receipt_coverage_and_original_cohort(self):
        self.assertEqual(len(self.rows), 48 * 7 * 2)
        keys = Counter((r["case"], r["editor"], r["path"], r["method"], r["bank"]) for r in self.rows)
        self.assertEqual(set(keys.values()), {1})
        expected = {"rome_stale": 4, "rome_fresh": 10, "memit_stale": 6, "memit_fresh": 8}
        for bank in a.BANKS:
            result = self.summary[bank]
            for m in a.run.METHODS:
                self.assertEqual({k: group[m]["cohort"] for k, group in result["by_editor_path"].items()},
                                 expected)
                for k, v in result["all"][m].items():
                    if k == "failures" or k.startswith("median_"):
                        continue
                    self.assertEqual(sum(block[m][k] for block in result["by_editor_path"].values()), v)
        self.assertEqual(self.summary["audit"]["states"], 336)

    def test_published_tables(self):
        out = a.run.OUT / "analysis"
        self.assertEqual(self.summary, a.read(out / "summary.json"))
        stream = StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(self.rows)
        self.assertEqual(stream.getvalue(), (out / "paired.csv").read_text())

    def test_substitutions_from_text_without_prefix_flags(self):
        def hit(p, key, target):
            text = p["text"][key]
            return text.startswith(target) and (len(text) == len(target) or
                                                text[len(target)] in " \t\r\n.,!?;:\"')]")

        old = {tuple(r["arm"]): r for r in a.read_lines(a.run.PREVIOUS / "development.jsonl")}
        counts = Counter()
        for row in a.read_lines(a.run.RAW):
            archived = old[tuple(row["arm"])]
            b, c = (archived["targets"][k] for k in "BC")
            native, = (z for z in archived["points"] if z["C_gain"] == 1 and z["B_boost"] == 0)
            cohort = hit(archived["before"], "B", b) and hit(native, "B", c)
            for bank in a.BANKS:
                for method, point in row[bank]["points"].items():
                    good = hit(point, "B", b) and hit(point, "C", c)
                    counts[bank, method, "joint"] += good
                    counts[bank, method, "rescued"] += cohort and good
                    counts[bank, method, "B_to_C"] += hit(point, "B", c)
                    for i in range(3):
                        key = f"B_para{i}"
                        ok = hit(row[bank]["before"], key, b)
                        counts[bank, method, "B_para_lost_to_C"] += ok and hit(point, key, c)
                        counts[bank, method, "B_para"] += hit(point, key, b)
                        counts[bank, method, "C_para"] += hit(point, f"C_para{i}", c)
        self.assertEqual(len(counts), 2 * 7 * 6)
        for (bank, method, metric), count in counts.items():
            self.assertEqual(self.summary[bank]["all"][method][metric], count)
