"""Synthetic invariants for the predeclared reversal and two distinct prompt banks."""
from copy import deepcopy
import io
from itertools import product
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_reversal as analysis
import audit_reversal as audit
import reversal_design as design
from edit_c_observations import PROBES, TARGETS, score

D0 = (1, 0)
D1 = (0.5, 0.125)


def point(near=0, b=2, joint=True, a=False):
    target = {k: " " + k[0] for k in TARGETS}
    before = {"ids": {k: [5] * 6 for k in PROBES}, "text": {k: " unknown" for k in TARGETS}}
    after = deepcopy(before)
    after["text"].update(target)
    if not joint:
        after["text"]["C"] = " no"
    if not a:
        after["text"]["A"] = " no"
    for i in range(b, 3):
        after["text"][f"B_para{i}"] = " no"
    for i in range(near):
        after["ids"][("geo" if i < 6 else "lang") + str(i % 6)] = [6] * 6
    return score(target, before, after, dict.fromkeys(design.PANELS, .01))


def entry(matched, baseline=None, constrained=None):
    return {"matched": matched, "choices": {k: {"dose": v} if v else None
            for k, v in zip(design.SELECTORS, (baseline, constrained), strict=True)}}


class ContrastTests(unittest.TestCase):
    def test_strict_sign_tie_and_empty_support(self):
        def verdict(x, y):
            return analysis.verdict(dict(near=x, B_para=-1), dict(near=y, B_para=2))
        self.assertTrue(verdict(-1, 1)["both"])
        self.assertEqual(verdict(1, -1)["near"], "opposite")
        self.assertEqual(verdict(0, 1)["near"], "tie")
        self.assertFalse(verdict(-1, -1)["both"])
        self.assertIsNone(verdict(None, 1)["both"])

    def test_per_triple_can_reverse_pooled_sign_without_imputing_unsupported(self):
        groups = [[(point(0), point(1))] * 4, [(point(2), point(0))], []]
        self.assertEqual(analysis.difference(groups[0] + groups[1], "near"), -2)
        self.assertAlmostEqual(analysis.weighted(groups, "near"), 0.5 / 12)
        self.assertIsNone(analysis.weighted([[]], "near"))

    def test_shared_coordinates_match_both_case_and_dose_without_conditioning_on_test(self):
        keys = ["one", "two", "three"]
        rows, frozen = {}, {}
        for k, e, path in product(keys, design.EDITORS, design.PATHS):
            doses = {"one": [D0] if e == "rome" else [D1],
                     "two": [D1] if e == "rome" else [D0], "three": [D0]}[k]
            frozen[design.label((k, e, path))] = entry(doses)
            good = (e == "rome") == (path == "fresh")
            rows[k, e, path] = {d: point(int(good), 2 if good else 1, joint=False) for d in doses}
        common = analysis.directional(frozen, keys, rows, common=True)
        self.assertTrue(common["pooled_delta"]["both"])
        for e in design.EDITORS:
            self.assertEqual(common[e]["n"], 1)
            self.assertEqual(common[e]["both_direct"], 0)
            self.assertEqual(common[e]["by_triple"]["one"]["near"], None)
            self.assertEqual(common[e]["by_triple"]["three"]["n"], 1)
        self.assertEqual(analysis.directional(frozen, keys, rows)["rome"]["n"], 3)

    def test_paired_masks_omit_abstentions(self):
        a, b = point(7), point(3)
        stats = analysis.paired([(a, b), (a, None), (None, b), (None, None)])
        self.assertEqual(stats["selection"], dict.fromkeys(("11", "10", "01", "00"), 1))
        self.assertEqual(stats["n"], 1)
        self.assertEqual(stats["axes"]["near"], {"values": [7, 3], "wins": [0, 0, 1]})
        self.assertEqual(stats["change_masks"]["geo"], {"11": 3, "10": 3, "01": 0, "00": 0})
        self.assertEqual(stats["change_masks"]["lang"]["10"], 1)
        self.assertEqual(stats["axes"]["B_para"]["wins"], [0, 1, 0])
        self.assertEqual(analysis.paired([(a, None)])["axes"]["near"]["values"], [None, None])


class ScheduleTests(unittest.TestCase):
    def test_separate_banks_and_same_choice_scored_once(self):
        e = entry([D1], D0, D0)
        self.assertEqual(design.scheduled(e, "matched"), [D1])
        self.assertEqual(design.scheduled(e, "policy"), [D0])
        self.assertEqual(design.scheduled(entry([D1]), "policy"), [])
        self.assertEqual(design.scheduled(entry([], D0), "matched"), [])
        with self.assertRaises(ValueError):
            design.scheduled(e, "unexpected")

    def test_abstention_stays_in_denominator_and_A_is_checked(self):
        stats = analysis.tally([point(), point(a=True), None, point(joint=False)])
        self.assertEqual(stats["scheduled"], 4)
        self.assertEqual(stats["both_direct"], 2)
        self.assertEqual(stats["abstained"], 1)
        self.assertEqual(stats["pass"], 1)
        self.assertEqual(stats["failures"], {"A_absent": 1, "joint": 1})

    def test_no_missing_or_unscheduled_arm(self):
        f = {design.label(arm): entry([], D0) for arm in design.arms()}
        with self.assertRaisesRegex(ValueError, "missing"):
            audit.validate_schedule([], f, "policy", {})
        with self.assertRaisesRegex(ValueError, "extra"):
            audit.validate_schedule([{"arm": ["unplanned"]}], f, "matched", {})

    def test_mixed_pre_and_wrong_dose_state_are_rejected(self):
        meta = {"pre": "a" * 64, "updates": {"B": "test"}}
        entry_data = dict(meta, eligibility=[{"dose": D0, "state": "b" * 64}])
        for pre, state in [("a", "c"), ("c", "b")]:
            p = dict(pre=pre * 64, state=state * 64, C_gain=1, B_boost=0)
            row = dict(meta, device="mps", targets={}, points=[p])
            with self.assertRaisesRegex(ValueError, "mixed state"):
                audit.verify_row(row, {}, entry_data, [D0])

    def test_case_normalization_and_panels(self):
        self.assertEqual(design.family("ＭARK—Twain "), design.family("Mark  Twain"))
        rows = design.cases()
        self.assertEqual(len(rows), 18)
        for k, case in rows.items():
            prompts, targets = design.probes(case, design.DEV)
            self.assertEqual(set(prompts), PROBES)
            self.assertEqual(list(prompts)[:3], list("BCA"))
            self.assertNotEqual(targets["B"], targets["C"])
            self.assertEqual(prompts["A"] == prompts["B"], case["pair"] == "conflicting_targets")
        self.assertEqual(len(list(design.arms())), 72)


class FrozenReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frozen, cls.data = audit.audit()
        cls.report = analysis.summarize(cls.frozen, cls.data)

    def test_rebuild_held_out_files(self):
        folder = design.OUT / "analysis"
        # Normalize tuple-valued fields through the JSON representation.
        self.assertEqual(json.loads(design.encode(self.report)), design.read(folder / "summary.json"))
        for name, write, args in [("points", analysis.points_csv, (self.frozen, self.data)),
                                  ("contrasts", analysis.contrasts_csv, (self.report,))]:
            out = io.StringIO()
            write(out, *args)
            self.assertEqual(out.getvalue(), (folder / (name + ".csv")).read_text())

    def test_original_table_and_new_support(self):
        old = self.report["wording"]["development"]["all"]
        for editor, n, changes, paraphrases in [("rome", 39, [417, 462], [71, 98]),
                                                ("memit", 17, [181, 175], [35, 21])]:
            self.assertEqual(old[editor]["n"], n)
            self.assertEqual(old[editor]["axes"]["near"]["values"], changes)
            self.assertEqual(old[editor]["axes"]["B_para"]["values"], paraphrases)
        new = self.report["new"]
        for e, n in zip(design.EDITORS, [43, 34], strict=True):
            self.assertEqual(new["matched"]["all"][e]["n"], n)
            self.assertEqual(new["matched"]["common"][e]["n"], 10)
            self.assertEqual(new["matched"]["common"][e]["supported"], 5)

    def test_every_decision_counted_once(self):
        for panel, n in [("new", 12), ("wording", 6)]:
            for e in design.EDITORS:
                stats = self.report[panel]["policy"][e]
                for p, s in product(design.PATHS, design.SELECTORS):
                    row = stats["counts"][p][s]
                    self.assertEqual(row["selected"] + row["abstained"], n)
                    self.assertLessEqual(row["pass"], row["both_direct"])
                    self.assertEqual(sum(stats["paths"][s]["selection"].values()), n)
                    self.assertEqual(sum(stats["selectors"][p]["selection"].values()), n)


if __name__ == "__main__":
    unittest.main()
