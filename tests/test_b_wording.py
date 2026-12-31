"""Crossed wording tests on synthetic pairs and the complete fixed-state archive."""
from copy import deepcopy
import csv
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_b_wording as study
from reuse_tools import read


class WordingTest(unittest.TestCase):
    def test_pair_only_the_named_factor(self):
        for i, axis in enumerate(study.AXES):
            first, = study.pairs(axis, False)
            self.assertEqual(first[0], study.ORIGINAL)
            cells = list(study.pairs(axis, True))
            self.assertEqual(len(cells), 4)
            self.assertEqual(len({x for pair in cells for x in pair}), 8)
            for x, y in cells:
                a, b = x.split("_"), y.split("_")
                self.assertEqual([j for j in range(3) if a[j] != b[j]], [i])
                self.assertEqual((a[i], b[i]), study.AXES[axis])

    def test_gains_losses_and_competition(self):
        poor = dict(hit=0, target=-3., other_lp=-1., margin=-2., the=-1.)
        good = dict(hit=1, target=-.75, other_lp=-2., margin=1.25, the=-3.)
        z = study.difference([(poor, good), (good, poor), (good, good)])
        self.assertEqual((z["gained"], z["lost"], z["net"], z["kept"], z["missed"]), (1, 1, 0, 1, 0))
        self.assertEqual((z["gained_both"], z["margin_delta"]), (1, 0))

    def test_prediction_requires_strict_lead(self):
        rows = [dict(split="all", method="replay_BC", pooled=0, axis=k, net=1, margin_delta=-1.)
                for k in study.AXES]
        self.assertEqual(study.predict(rows), dict(net_gain_leads=False, positive_margin=False))
        rows[-1]["net"] = 2
        self.assertEqual(study.predict(rows), dict(net_gain_leads=True, positive_margin=False))
        rows[-1]["margin_delta"] = .01
        self.assertTrue(all(study.predict(rows).values()))

    def test_bad_margin_and_continuation_rejected(self):
        point = dict(ids={"k": [1, 50256]}, text={"k": " Wordless"},
                     first={"k": dict(target=-.5, the=-2., other=2, other_lp=-2., margin=1.5)})
        r = dict(target=1, the=2)
        result = study.validate(point, "k", r, " Word")
        self.assertEqual((result["hit"], result["first"]), (0, 1))
        for field in ("margin", "ids"):
            changed = deepcopy(point)
            if field == "margin":
                changed["first"]["k"]["margin"] = -.01
            else:
                changed["ids"]["k"] = [50256, 1]
            with self.assertRaises(ValueError):
                study.validate(changed, "k", r, " Word")

    def test_archive_coverage_and_export(self):
        rows, evidence = study.verify()
        self.assertEqual(len(rows), 48 * 9 * 11)
        self.assertEqual(evidence, dict(repeated=48 * 9 * 4, drift=[]))
        with self.assertRaises(ValueError):
            study.contrasts(rows[:-1] + [rows[0]])
        out = study.task.OUT / "analysis"
        tables = study.contrasts(rows)
        evidence.update(study.predict(tables["contrasts.csv"]))
        self.assertEqual(evidence, read(out / "summary.json"))
        for name, table in {"queries.csv": rows, **tables}.items():
            with (out / name).open() as stream:
                self.assertEqual(list(csv.DictReader(stream)), [{k: str(v) for k, v in r.items()} for r in table])
