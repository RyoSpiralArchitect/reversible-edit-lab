"""Schedule integrity and decision boundaries for prospective one-pass replay."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import one_pass_plan as p
import score_one_pass as score


class ProtocolTest(unittest.TestCase):
    def test_disjoint_panels(self):
        cases, assignment = p.allocate()
        self.assertEqual(len(p.arms(cases)), 48)
        used, questions = p.history()
        for k, case in cases.items():
            novel = p.panel(k) == "novel"
            self.assertEqual(len(p.methods(k)), 4 if novel else 6)
            if novel:
                for key in "ABC":
                    for value in (case[key]["subject"], case[key]["target_new"]["str"].strip()):
                        self.assertIn(value, assignment["families"])
                        self.assertNotIn(p.family(value), used)
                        self.assertFalse(any(p.plan.contains(q, value) for q in questions))

    def test_identical_totals_can_hide_losses(self):
        rows = [dict(case="a", editor="rome", key=i, method=method, hit=v)
                for method, hits in (("guard", [1, 0]), ("replay", [0, 1]))
                for i, v in enumerate(hits)]
        change = score.transitions(rows, "hit", "guard")
        self.assertEqual(change, dict(gained=1, lost=1, n=2, delta=0))
        for bad in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                score.transitions(bad, "hit", "guard")

    def test_direct_and_retention_are_independent_gates(self):
        a = dict(n=24, B_before=24, B_direct=24, C_direct=24, joint=24,
                 B_para_before=20, B_para=20, C_para=66, A_present=0, B_to_C=0,
                 passed=18, chain_passed=10, near=dict(continuous=30, clean=40, chain_changed=24),
                 far=dict(continuous=40, clean=40, chain_changed=12))
        b = dict(deepcopy(a), B_para_before=52, B_para=52, C_para=60, passed=24, chain_passed=24)
        b["near"]["continuous"] += 1
        table = dict(guard=a, without_a=a, replay=b)
        d = score.decision(table, 0)
        self.assertTrue(d["strict"] and d["mechanism"])
        self.assertFalse(d["aggregate"]["overall"])
        b.update(C_para=66, chain_passed=23, B_para_before=20)
        d = score.decision(table, 0)
        self.assertTrue(d["aggregate"]["overall"])
        self.assertFalse(d["strict"] or d["mechanism"])
        self.assertIn("withheld", score.decision(table, 1))
        b["near"].update(clean=0, continuous=0)
        a["near"].update(clean=0, continuous=0)
        self.assertIsNone(score.decision(table, 0)["aggregate"]["continuous"])
