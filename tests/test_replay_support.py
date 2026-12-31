"""Regression examples from the independent replay review."""
from pathlib import Path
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
            self.assertEqual(passing["any_miss"], 17 if panel == "wording" else 16)
            self.assertEqual(passing["eligible"], 20 * passing["passing"])
            for comparison in data[panel]["all"].values():
                for group, n in [("near", 192), ("far", 288)]:
                    self.assertEqual((comparison[group]["eligible"], comparison[group]["n"]), (n, 576))
