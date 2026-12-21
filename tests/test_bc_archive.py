"""Cross-check saved transitions without reading local optimizer caches."""
from collections import Counter
import csv
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_bc as a
import bc_plan as p


class BCArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report, cls.tables = a.analyze()
        cls.folder = a.OUT / "analysis"

    def test_artifacts_match(self):
        self.assertEqual(self.report, a.read(self.folder / "summary.json"))
        self.assertEqual({k: len(v) for k, v in self.tables.items()},
                         dict(arms=192, facts=9216, edits=1728, questions=192))
        for name, rows in self.tables.items():
            stream = StringIO()
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            self.assertEqual(stream.getvalue(), (self.folder / (name + ".csv")).read_text())

    def test_independent_transition_counts(self):
        bank = a.read(a.OUT / "prompts.json")
        gold = p.answers(bank)

        def correct(point, k):
            for word in gold[k]:
                text = point["controls"][k]
                remainder = text.removeprefix(" " + word)
                if text != remainder and (not remainder or remainder[0] in " \t\r\n.,!?;:\"')]"):
                    return True
            return False

        totals = Counter()
        for row in a.read_lines(a.RAW):
            for cell, z in row["points"].items():
                for k in gold:
                    group = "far" if "far" in k else "near"
                    start = correct(row["clean"], k)
                    after_b = correct(row["pre"][cell[0]], k)
                    end = correct(z, k)
                    totals[cell, group, "clean"] += start
                    totals[cell, group, "kept_B"] += start and after_b
                    totals[cell, group, "continuous"] += start and after_b and end
                    totals[cell, group, "recovered"] += start and not after_b and end
                    totals[cell, group, "lost_C"] += start and after_b and not end
                    totals[cell, group, "final"] += end
        self.assertEqual(len(totals), 48)
        for (cell, group, k), n in totals.items():
            self.assertEqual(self.report["all"][cell][group][k], n)

    def test_repeated_arms_and_question_integrity(self):
        cases, _ = p.old.inputs()
        panel = a.read(a.OUT / "prompts.json")
        panel["extra"]["far"][0] = a.read(p.previous.OUT / "prompts.json")["bank"]["far"][0]
        with self.assertRaisesRegex(ValueError, "exposed question"):
            p.seal(cases, panel)
        for group in p.GROUPS:
            result = self.report["all"]
            self.assertEqual(len({result[c][group]["clean"] for c in p.CELLS}), 1)
            for x, y in (("00", "01"), ("10", "11")):
                self.assertEqual(result[x][group]["kept_B"], result[y][group]["kept_B"])
            for c in p.CELLS:
                for k in ("clean", "before", "continuous", "kept_final", "lost_C", "final"):
                    sub = self.report["by_editor_path"]
                    self.assertEqual(sum(r[c][group][k] for r in sub.values()), result[c][group][k])

    def test_supplemental_splits_reconcile_without_changing_gate(self):
        from report_bc import describe
        result = describe(self.tables)
        self.assertEqual(result, a.read(self.folder / "breakdown.json"))
        for g in p.GROUPS:
            for bit in "01":
                paired = result["conditional_C"][bit][g]
                off = self.report["all"][bit + "0"][g]
                on = self.report["all"][bit + "1"][g]
                self.assertEqual(paired["n"], off["before"])
                self.assertEqual(paired["n"], paired["both"] + paired["neither"] + paired["gain"] + paired["loss"])
                self.assertEqual(paired["both"] + paired["gain"], on["kept_from_pre"])
                self.assertEqual(paired["both"] + paired["loss"], off["kept_from_pre"])
            keys = ("far", "extra_far") if g == "far" else ("geo", "lang", "extra_geo", "extra_lang")
            for c in p.CELLS:
                self.assertEqual(sum(result["subsets"][k][c]["both"] for k in keys),
                                 self.report["all"][c][g]["continuous"])
