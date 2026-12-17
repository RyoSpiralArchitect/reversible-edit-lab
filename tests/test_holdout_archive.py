"""The published run can be verified without a GPU, model, or Git history."""
from collections import Counter
import csv
from io import StringIO
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import holdout_plan as plan
import report_holdout
import score_holdout
from reversal_design import digest


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out, _ = plan.locations(plan.read(plan.PLAN))
        cls.m = plan.read(cls.out / "manifest.json")
        cls.ledger, cls.data, cls.summary = score_holdout.audit(plan.PLAN)

    def test_digest_precedes_release_and_families_are_retired(self):
        bank = self.out / "prompts.json"
        sealed = plan.read(self.out / "sealed.json")
        self.assertEqual(digest(bank), self.m["bank_sha256"])
        self.assertEqual(plan.read(bank), sealed["bank"])
        self.assertEqual(plan.fingerprint(sealed), self.m["sealed"])
        self.assertEqual(self.m["registered"][:10], "2026-12-17")  # UTC, already Dec 18 JST
        times = [self.m["registered"], *[plan.read(self.out / (f + ".started.json"))["utc"]
                                        for f in ("prepare", "search", "lock")],
                 plan.read(self.out / "lock.json")["utc"], plan.read(self.out / "evaluate.started.json")["utc"]]
        self.assertEqual(times, sorted(times))
        successor = dict(plan.read(plan.PLAN), run="future", exclude_runs=[self.out.name])
        history = plan.inventory(successor)
        with self.assertRaisesRegex(ValueError, "insufficient disjoint"):
            plan.allocate(successor, history)
        with self.assertRaisesRegex(ValueError, "used template"):
            plan.seal(self.m["cases"], sealed["bank"], {}, history)

    def test_frozen_denominators_and_shared_evaluations(self):
        self.assertEqual(len({d["id"] for d in self.ledger["decisions"]}), 144)
        counts = Counter(d["panel"] for d in self.ledger["decisions"])
        self.assertEqual(counts, {"new": 96, "wording": 48})
        n = Counter()
        for row in plan.read_lines(self.out / "evaluation.jsonl"):
            n[self.m["cases"][row["arm"][0]]["panel"]] += len(row["points"])
        self.assertEqual(n, {"new": 66, "wording": 28})
        self.assertEqual(Counter(status for status, _ in self.data.values()), {"measured": 100, "abstain": 44})

    def test_regenerate_every_export(self):
        directory = self.out / "analysis"
        self.assertEqual(json.loads(json.dumps(self.summary)), plan.read(directory / "summary.json"))
        csv_text = StringIO()
        score_holdout.write_csv(csv_text, self.ledger, self.data)
        self.assertEqual(csv_text.getvalue().encode(), (directory / "decisions.csv").read_bytes())
        rows = list(report_holdout.native_rows(self.m["cases"], self.ledger, self.data,
                                              plan.read_lines(self.out / "development.jsonl")))
        saved = list(csv.DictReader((directory / "native.csv").read_text().splitlines()))
        self.assertEqual([{k: str(v) for k, v in r.items()} for r in rows], saved)
        new = [r for r in rows if r["panel"] == "new"]
        for k, n in {"scheduled": 48, "development_joint": 10, "lost_B": 33, "lost_B_to_C": 28,
                     "C_after": 48, "joint_over_near": 10, "native_untested": 38}.items():
            self.assertEqual(sum(r[k] for r in new), n)


if __name__ == "__main__":
    unittest.main()
