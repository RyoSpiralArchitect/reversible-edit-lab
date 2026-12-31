"""Regression examples from the independent replay review."""
from pathlib import Path
from copy import deepcopy
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_replay_support as support
from one_pass_plan import OUT, read


class SupportTest(unittest.TestCase):
    def test_retired_topic_with_replaced_name(self):
        bank = read(OUT / "prompts.json")
        support.check_near(bank, include_replay=False)
        with self.assertRaisesRegex(ValueError, "retired"):
            support.check_near(bank)
        for block in (bank["primary"]["bank"], bank["extra"]):
            first = block["geo"][0]
            for sentence in ("The national capital of Utah is", "For Croatia, write down the capital:",
                             "A travel map marks the capital of Croatia as"):
                block["geo"][0] = sentence
                with self.assertRaisesRegex(ValueError, "retired"):
                    support.check_near(bank, include_replay=False)
            block["geo"][0] = first

    def test_each_retired_block_and_group(self):
        p = support.p
        banks = [support.DEV, read(p.plan.PAST / "matched.json"), read(p.plan.PAST / "policy.json"),
                 read(p.old.PREVIOUS / "sealed.json")["bank"], read(p.previous.CALIBRATION),
                 read(p.previous.OUT / "prompts.json")["bank"]]
        old = read(p.bc.OUT / "prompts.json")
        bank = read(OUT / "prompts.json")
        for retired in banks + [old["primary"]["bank"], old["extra"]]:
            for group in ("geo", "lang"):
                altered = deepcopy(bank)
                altered["extra"][group][0] = retired[group][0]
                with self.assertRaisesRegex(ValueError, "retired near shape in extra"):
                    support.check_near(altered, include_replay=False)

    def test_comparison_support(self):
        rows = [dict(case="A", editor="rome", key=i, method=m, clean=i < 2, continuous=int(i == hit))
                for m, hit in (("guard", 0), ("replay", 1)) for i in range(3)]
        self.assertEqual(support.matched(rows, "guard"), dict(n=3, eligible=2, gained=1, lost=1, delta=0))
        self.assertEqual(support.matched([r for r in rows if not r["clean"]], "guard")["eligible"], 0)
        rows[-1]["clean"] = True
        with self.assertRaises(ValueError):
            support.matched(rows, "guard")

    def test_saved_denominators(self):
        data = support.audit()
        for panel in ("wording", "novel"):
            passing = data[panel]["replay_passing_both"]
            self.assertEqual(passing, dict(passing=21, any_miss=17, eligible=420, missed=28, recovered=2)
                             if panel == "wording" else
                             dict(passing=22, any_miss=16, eligible=440, missed=30, recovered=7))
            for comparison in data[panel]["all"].values():
                for group, n in [("near", 192), ("far", 288)]:
                    self.assertEqual((comparison[group]["eligible"], comparison[group]["n"]), (n, 576))
