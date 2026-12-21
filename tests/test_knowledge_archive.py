"""Cross-check answers independently of the stored target flags and the scorer."""
from collections import Counter
import csv
from io import StringIO
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_knowledge as a


class KnowledgeArchive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result, cls.tables = a.analyze()
        cls.folder = a.run.OUT / "analysis"

    def test_tables_and_schedule(self):
        self.assertEqual(self.result, a.read(self.folder / "summary.json"))
        self.assertEqual({k: len(v) for k, v in self.tables.items()},
                         dict(arms=288, facts=6912, questions=144))
        for name, rows in self.tables.items():
            stream = StringIO()
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            self.assertEqual(stream.getvalue(), (self.folder / (name + ".csv")).read_text())

    def test_answer_counts_from_continuations(self):
        gold = a.read(a.run.OUT / "prompts.json")["answers"]

        def accepted(z, key):
            text = z["controls"][key]
            for word in gold[key]:
                tail = text.removeprefix(" " + word)
                if text != tail and (not tail or tail[0] in " \t\r\n.,!?;:\"')]"):
                    return True
            return False

        totals = Counter()
        for row in a.read_lines(a.run.RAW):
            for key in gold:
                clean = accepted(row["clean"], key)
                eligible = accepted(row["before"], key)
                ref = accepted(row["points"]["guard"], key)
                group = "far" if key.startswith("far") else "near"
                for m, point in row["points"].items():
                    correct = accepted(point, key)
                    totals[m, group, "eligible"] += eligible
                    totals[m, group, "retained"] += eligible and correct
                    totals[m, group, "clean_retained"] += eligible and clean and correct
                    totals[m, group, "gained"] += correct and not eligible
                    totals[m, group, "win"] += eligible and correct and not ref
                    totals[m, group, "loss"] += eligible and ref and not correct
        self.assertEqual(len(totals), 72)
        for (m, group, metric), count in totals.items():
            self.assertEqual(count, self.result["all"][m][group][metric])

    def test_prevent_reuse_and_answer_leakage(self):
        cases, _ = a.run.old.inputs()
        panel = a.read(a.run.OUT / "prompts.json")
        panel["bank"]["far"][0] = a.read(a.run.CALIBRATION)["far"][0]
        with self.assertRaisesRegex(ValueError, "used template"):
            a.run.seal(cases, panel)
        panel = a.read(a.run.OUT / "prompts.json")
        panel["answers"]["geo0"] = [panel["subjects"][0]]
        with self.assertRaisesRegex(ValueError, "invalid answer"):
            a.run.seal(cases, panel)

    def test_paired_transition_counts(self):
        from report_knowledge import breakdown
        counts = breakdown(self.tables)
        self.assertEqual(counts, a.read(self.folder / "transitions.json"))
        for k in ("joint", "passed"):
            cells = counts[k]
            self.assertEqual(sum(cells.values()), 48)
            self.assertEqual(cells["10"] + cells["11"], self.result["all"]["guard"][k])
            self.assertEqual(cells["01"] + cells["11"], self.result["all"]["mixed"][k])
        for group in ("near", "far"):
            for name in ("guard", "mixed"):
                ref = self.result["all"][name][group]
                self.assertEqual(counts[group]["all"][name + "_kept"], ref["retained"])
                self.assertEqual(counts[group]["clean_correct"][name + "_kept"], ref["clean_retained"])
