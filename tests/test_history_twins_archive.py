"""Cross-check all archived tables, paired sources and failure paths without a model."""
from copy import deepcopy
import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_history_twins as au
import contrast_history_twins as contrast
import readout_history_twins as readout
import compare_history_rounding as rounding
import check_history_ranks as ranks
import score_history_twins as score
import twin_plan as t
from reuse_tools import digest, read, read_lines


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.bank, cls.raw = score.receipts()
        cls.arm = next(iter(cls.raw["history"]))
        cls.mate = (t.twins(cls.cases)[cls.arm[0]], cls.arm[1])

    def test_exact_reexport(self):
        for line in (t.OUT / "SHA256SUMS").read_text().splitlines():
            expected, path = line.split("  ", 1)
            self.assertEqual(digest(t.OUT / path), expected)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "tables"
            score.export(out, False)
            for name in ("arms.csv", "groups.csv", "summary.json"):
                self.assertEqual((out / name).read_bytes(), (t.OUT / "analysis" / name).read_bytes())

    def test_sources_pairing_and_drift(self):
        arm, other = self.arm, self.mate
        for stage, key in (("compact", "vectors"), ("addition", "factors"), ("write", "twin"),
                           ("write", "recipient"), ("compile", "history")):
            with self.subTest(stage=stage, key=key):
                altered = {**self.raw, stage: dict(self.raw[stage])}
                altered[stage][arm] = {**self.raw[stage][arm], key: self.raw[stage][other][key]}
                self.assertNotEqual(altered[stage][arm][key], self.raw[stage][arm][key])
                with self.assertRaisesRegex(ValueError, "factor or donor"):
                    score.verify_arm(altered, arm, other)
        with self.assertRaisesRegex(ValueError, "factor or donor"):
            score.verify_arm(self.raw, arm, arm)

    def test_state_equality_is_a_measured_outcome(self):
        copied = {**self.raw, "compact": dict(self.raw["compact"])}
        for field in ("pre", "state"):
            chosen = deepcopy(copied["compact"][self.arm])
            chosen[field] = "0"*64
            copied["compact"][self.arm] = chosen
            _, equal = score.verify_arm(copied, self.arm, self.mate)
            self.assertEqual(equal[field], 0)

    def test_jointly_impossible_direction(self):
        self.assertEqual(au.geometry(read_lines(au.h.OUT / "write.jsonl")), 96)
        self.assertEqual(au.geometry(self.raw["write"].values()), 64)
        # p = 0, q = 2. At error = 4 the other perpendicular points backwards.
        with self.assertRaisesRegex(ValueError, "donor cosine"):
            au.feasible(dict(a=2., projection=0., donor_cos=.5, error=4.))
        au.feasible(dict(a=2., projection=0., donor_cos=-1., error=4.), dict(along=0.))
        with self.assertRaisesRegex(ValueError, "donor projection"):
            au.feasible(dict(a=2., projection=0., donor_cos=-1., error=4.), dict(along=1.))

    def test_first_layer_diagnostic_is_separate(self):
        with contrast.PATH.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 16)
        contrast.verify(rows)
        for key, value, reason in (("Au2", "0"*64, "input columns"), ("ss", "0", "inconsistent contrast"),
                                   ("source1", rows[-1]["source1"], "wrong A/B")):
            with self.assertRaisesRegex(ValueError, reason):
                contrast.verify([{**rows[0], key: value}, *rows[1:]])

    def test_linear_readout_uses_whole_direction_and_retains_ties(self):
        import numpy as np
        b = np.array([1., -2., 1.])
        v = np.array([1., 2., 3.])
        for scale in (-6., .3, 10.):
            self.assertTrue(np.allclose(readout.projected(scale*b + v, b), v))
        tie = readout.measure(v, np.array([v, v, v*3]), 0, 1)
        self.assertEqual((tie["margin"], tie["rank"]), (0., 2))
        self.assertEqual(readout.signs([1., 0., -1.]), dict(positive=1, tie=1, negative=1))
        with self.assertRaisesRegex(ValueError, "invalid columns"):
            readout.projected(v, np.zeros(3))

    def test_old_city_readout(self):
        with (readout.OUT / "readout.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(au.link_columns(self.raw), 32)
        self.assertEqual(readout.summarize(rows), read(readout.OUT / "readout.json"))
        for key, value in (("other", rows[0]["city"]), ("memo", "a"*64),
                           ("residual_margin", "nan"), ("response_rank", "50258")):
            with self.assertRaises(ValueError):
                readout.summarize([{**rows[0], key: value}, *rows[1:]])
        with self.assertRaises(ValueError):
            readout.summarize(rows[:-1])

    def test_previous_condition_denominators(self):
        with rounding.PATH.open() as f:
            rows = list(csv.DictReader(f))
        rounding.verify(rows)
        self.assertEqual(len(rows), 96)
        with self.assertRaisesRegex(ValueError, "saved state"):
            rounding.verify([{**rows[0], "memo": rows[-1]["memo"]}, *rows[1:]])
        with self.assertRaisesRegex(ValueError, "numeric difference"):
            rounding.verify([{**rows[0], "unequal": "1"}, *rows[1:]])

    def test_signed_rank_comparison_is_identified_as_a_followup(self):
        with (readout.OUT / "readout.csv").open() as f:
            twins = {(r["case"], r["editor"]): r for r in csv.DictReader(f)}
        with (readout.OUT / "ranks.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(ranks.check_rows(rows, twins)), 8)
        bad = [{**rows[0], "negative_b": "50257"}, *rows[1:]]
        with self.assertRaisesRegex(ValueError, "opposite ranks"):
            ranks.check_rows(bad, twins)
        with self.assertRaisesRegex(ValueError, "wrong B swap"):
            ranks.check_rows([{**rows[0], "other_bc": rows[0]["bc"]}, *rows[1:]], twins)
        with self.assertRaisesRegex(ValueError, "no alternative B"):
            ranks.check_rows([*rows[:-1], {**rows[-1], "other_b_rank": "0"}], twins)

    def test_rank_city_tokens_agree_across_editors_and_stay_unique(self):
        with (readout.OUT / "readout.csv").open() as f:
            twins = {(r["case"], r["editor"]): r for r in csv.DictReader(f)}
        with (readout.OUT / "ranks.csv").open() as f:
            rows = list(csv.DictReader(f))
        oxford = next(r["city_id"] for r in rows if r["city"] == "Oxford")
        for editors, reason in (({"rome"}, "inconsistent city ID"), ({"rome", "memit"}, "distinct city IDs")):
            bad = [{**r, "city_id": oxford} if r["city"] == "Kabul" and r["editor"] in editors else r
                   for r in rows]
            with self.assertRaisesRegex(ValueError, reason):
                ranks.check_rows(bad, twins)

    def test_new_questions_and_denominators(self):
        summary = read(t.OUT / "analysis/summary.json")
        self.assertEqual(summary["continuations"], 32*11*57)
        prompts = [score.bc.compiled(c, self.bank)[0] for c in self.cases.values()]
        self.assertEqual(len({p[f"B_para{i}"] for p in prompts for i in range(3)}), 24)
        self.assertEqual(len({p[f"C_para{i}"] for p in prompts for i in range(3)}), 24)
        for ed, contrasts in summary["replay_vs"].items():
            totals = summary["totals"][ed]
            for m, result in contrasts.items():
                for label, hit in (("B_pre", "B_para_before"), ("B_final", "B_para")):
                    s = result[label]
                    self.assertEqual((s["n"], sum(s["groups"].values())), (48, 8))
                    self.assertEqual(s["gained"] - s["lost"], totals["replay"][hit] - totals[m][hit])
        for method, totals in summary["totals"]["all"].items():
            self.assertEqual(totals["n"], 32)
            self.assertEqual((totals["near_eligible"], totals["far_eligible"]), (256, 384))
            self.assertLessEqual(totals["all_criteria"], min(totals["both"], totals["perfect"], totals["all_kept"]))
