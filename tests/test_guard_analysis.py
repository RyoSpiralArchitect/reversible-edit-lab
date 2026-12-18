"""Synthetic checks of the intervention endpoints and evidence boundary."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_guard_b as a
from edit_c_observations import PROBES, TARGETS

TARGETS_BY_KEY = {k: {"B": " Atlanta", "C": " Dover", "A": " Kabul"}[k[0]] for k in TARGETS}


def sample(b=" Atlanta.", c=" Dover.", b_para=" Atlanta."):
    text = {k: {"B": b if k == "B" else b_para, "C": c, "A": " Other."}[k[0]] for k in TARGETS}
    return dict(ids={k: [1] * 6 for k in PROBES}, text=text, prefix=a.prefixes(text, TARGETS_BY_KEY),
                first={k: dict(B=-1, C=-3, margin=1) for k in TARGETS - {"A"}},
                state="frozen", kl={k: 0. for k in PROBES})


class Readout(unittest.TestCase):
    def setUp(self):
        self.before = sample(c=" Other.")
        self.native = sample(b=" Dover,", b_para=" Dover,")

    def test_incorrect_rescue_and_target_word_boundary(self):
        def stats(p):
            return a.readout(self.before, self.native, p, TARGETS_BY_KEY, True)
        self.assertEqual(stats(self.native)["persistent"], 1)
        self.assertEqual(stats(sample(b=" Doverport"))["other_wrong"], 1)
        self.assertEqual(stats(sample(c=" Other"))["recovered_B_only"], 1)
        self.assertEqual(stats(sample(c=" Other"))["rescued"], 0)
        self.assertEqual(stats(sample())["rescued"], 1)
        self.assertEqual(stats(sample())["B_para_rescued"], 3)
        self.assertEqual(stats(sample())["passed"], 1)
        self.assertEqual(stats(sample(b_para=" Other"))["passed"], 0)

    def test_all_substitutions_and_conditional_substitutions_are_distinct(self):
        row = a.readout(sample(b=" Other", b_para=" Other"), sample(), self.native, TARGETS_BY_KEY, False)
        self.assertEqual(row["B_to_C"], 1)
        self.assertEqual(row["B_lost_to_C"], 0)
        self.assertEqual(row["B_para_to_C"], 3)
        self.assertEqual(row["B_para_lost_to_C"], 0)
        self.assertEqual(row["new_intrusion"], 1)
        self.assertEqual(row["persistent"], 0)

    def test_state_prefix_and_kl_integrity(self):
        def validate(p):
            a.validate_output(p, TARGETS_BY_KEY, "frozen")
        validate(self.native)
        for key, value in (("state", "changed"), ("prefix", {}), ("kl", {}),
                           ("kl", dict(self.native["kl"], B=float("nan")))):
            with self.assertRaises(ValueError):
                validate(dict(self.native, **{key: value}))

    def test_criteria_are_conjunctive(self):
        dev = {k: dict(joint=1) for k in ("native", "half", "decoy")}
        dev["guard"] = dict(rescued=1, C_direct=2, n=2, new_intrusion=0, joint=2)
        wording = {k: dict(B_para_lost_to_C=int(k == "native"), B_para=2, C_para=2)
                   for k in ("native", "guard")}
        self.assertTrue(a.verdict(dev, wording, False)["direct"])
        self.assertTrue(a.verdict(dev, wording, False)["wording"])
        self.assertIsNone(a.verdict(dev, wording, True)["direct"])
        for key, value in (("rescued", 0), ("C_direct", 1), ("new_intrusion", 1), ("joint", 1)):
            case = deepcopy(dev)
            case["guard"][key] = value
            self.assertFalse(a.verdict(case, wording, False)["direct"])
        wording["guard"]["C_para"] = 1
        self.assertFalse(a.verdict(dev, wording, False)["wording"])
