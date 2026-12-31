"""Protocol and negative controls for the same-subject transfer study."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_history_twins as score
import twin_plan as t
from reuse_tools import read


class TwinsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = read(t.SPEC)
        cls.cases = t.allocate(cls.spec)

    def test_assignment_and_negative_controls(self):
        mates = t.twins(self.cases)
        self.assertEqual(len(mates), 16)
        self.assertEqual(len(t.p.arms(self.cases)), 32)
        for k, mate in mates.items():
            self.assertEqual(mates[mate], k)
            self.assertNotEqual(k, mate)
        for field in ("B", "C", "A"):
            altered = deepcopy(self.cases)
            k = next(iter(mates))
            if field == "A":
                altered[k]["A"] = altered[mates[k]]["A"]
            else:
                altered[k][field]["subject"] = "stranger"
            with self.assertRaises(ValueError):
                t.twins(altered)

    def test_retired_entities_and_alias(self):
        for value in ("Malawi", "Tuvalu", "Swaziland", "Egypt"):
            altered = deepcopy(self.spec)
            altered["countries"][0] = value
            with self.assertRaisesRegex(ValueError, "exposed family"):
                t.allocate(altered)

    def test_seal_rejects_repeated_or_answer_bearing_forms(self):
        fixture = dict(capital=["Trial %d in {}" % i for i in range(3)],
                       language=["Test %d in {}" % i for i in range(3)], a_capital="Remember {} here")
        envelope = t.seal(self.cases, fixture)
        self.assertEqual(len(envelope["rendered"]), 16)
        prior = read(t.p.OUT / "prompts.json")["primary"]["bank"]
        for key in (prior["capital"][0], fixture["capital"][1],
                    "In a guide to {}, the symbol marking the capital points to the city of",
                    "The answer is {} or Dallas"):
            bad = deepcopy(fixture)
            bad["capital"][0] = key
            with self.assertRaises(ValueError):
                t.seal(self.cases, bad)
        with self.assertRaises(ValueError):
            t.seal(self.cases, dict(fixture, extra=[]))

    def test_own_and_alternative_targets_use_word_boundaries(self):
        state = {"text": dict(B=" London.", B_para0=" Oxford,", B_para1=" Londoner",
                              B_para2=" Oxfordshire")}
        counts = score.competing_answers(state, state, " London", " Oxford")
        for phase in ("pre", "final"):
            self.assertEqual(counts["own_A_on_B_" + phase], 1)
            self.assertEqual(counts["own_A_on_B_" + phase + "_para"], 0)
            self.assertEqual(counts["donor_A_on_B_" + phase], 0)
            self.assertEqual(counts["donor_A_on_B_" + phase + "_para"], 1)

    def test_directional_requirements_are_separate(self):
        pairs = {ed: {m: {k: {"delta": 1} for k in score.PHASES} for m in t.METHODS[:-1]}
                 for ed in ("rome", "memit")}
        self.assertEqual(score.prediction(pairs, True), dict(identity=True, strength=True))
        self.assertEqual(score.prediction(pairs, False), dict(identity=None, strength=None))
        for test, controls in score.PREDICTIONS.items():
            for control in controls:
                for step in score.PHASES:
                    altered = deepcopy(pairs)
                    altered["rome"][control][step]["delta"] = 0
                    self.assertFalse(score.prediction(altered, True)[test])

    def test_both_swap_directions_count_even_when_totals_tie(self):
        rows = [dict(editor=e, group=c["group"], case=n, method=m, joint=1, both=1, B_direct=1, C_direct=1,
                     **{field + str(i): int(n.endswith("1") == (m == "replay")) for i in range(3)
                        for field in (*score.PHASES, "C_final")})
                for n, c in self.cases.items() for e in t.plan.EDITORS for m in t.METHODS]
        comparisons, details = score.compare(rows)
        self.assertEqual(len(details), 128)
        for row in details:
            self.assertEqual((row["gained"], row["lost"], row["delta"]), (3, 3, 0))
        self.assertEqual(comparisons["memit"]["matched"]["B_final"]["groups"]["tie"], 8)
        with self.assertRaises(ValueError):
            score.compare(rows[:-1])
