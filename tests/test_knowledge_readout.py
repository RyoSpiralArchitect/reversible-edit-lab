from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_knowledge as a


class FactualReadout(unittest.TestCase):
    def test_whole_answer_and_aliases(self):
        for text, expected in ((" two.", 1), (" 2, next", 1), (" Two", 0), (" 20", 0), (" twofold", 0)):
            self.assertEqual(a.answer(text, ["2", "two"]), expected)
        self.assertEqual(a.answer(" Neil Armstrong.", ["Neil Armstrong"]), 1)
        self.assertEqual(a.answer(" Neil Young.", ["Neil Armstrong"]), 0)

    def test_changes_do_not_define_retention(self):
        keys = ["geo0", "geo1", "far0", "far1"]
        gold = {k: ["yes"] for k in keys}

        def point(*seq):
            values = dict(zip(keys, seq))
            return dict(controls={k: (" yes." if n == 1 else " yes indeed" if n == 2 else " no")
                                  for k, n in values.items()},
                        ids={k: [n] for k, n in values.items()}, kl=dict.fromkeys(keys, 0.1),
                        answer_logmass=dict.fromkeys(keys, -1.))
        rows = list(a.score_facts(point(1, 0, 1, 1), point(1, 1, 0, 1),
                                  point(0, 1, 0, 1), point(2, 0, 1, 1), gold))
        table = a.summarize_facts(rows)
        self.assertEqual([table[k] for k in ("eligible", "retained", "lost", "gained")], [3, 2, 1, 1])
        self.assertEqual([table[k] for k in ("changed", "changed_retained", "win", "loss")], [3, 1, 1, 1])
        self.assertEqual(table["clean_retained"], 2)

    def test_factual_improvement_cannot_offset_collateral_damage(self):
        common = dict(B_retained=42, B_before=42, B_to_C=0, new_A=0, C_direct=46, joint=40,
                      B_para=100, C_para=100, passed=12)
        ref = dict(**common, near=dict(eligible=12, retained=10, changed=7),
                   far=dict(eligible=8, retained=7, changed=4))
        test = deepcopy(ref)
        group = dict(guard=ref, mixed=test, shuffled=ref)
        test["near"].update(retained=11, changed=6)
        test["passed"] += 1
        self.assertTrue(a.verdict(group, 0)["overall"])
        test["far"]["changed"] += 1
        self.assertTrue(a.verdict(group, 0)["retention"])
        self.assertFalse(a.verdict(group, 0)["locality"])
        test["far"]["retained"] -= 1
        self.assertFalse(a.verdict(group, 0)["retention"])
        test["C_direct"] -= 1
        self.assertFalse(a.verdict(group, 0)["edits"])
        ref["near"]["eligible"] = 0
        self.assertIsNone(a.verdict(group, 0)["retention"])
        self.assertEqual(a.verdict(group, 1), {"withheld": "reference drift"})
