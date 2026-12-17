"""Synthetic objective, selection, matching and archive integrity checks."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_edit_c_pareto as analysis
import edit_c_observations as obs

LIMITS = json.loads(obs.POLICY.read_text())
TARGETS = {k: " " + k[0] for k in obs.TARGETS}


def output():
    return {"ids": {key: [9, 10, 11, 12, 13, 14] for key in obs.PROBES},
            "text": {key: " x" if key == "A" else TARGETS[key] + "." for key in obs.TARGETS}}


def point(**overrides):
    p = obs.score(TARGETS, output(), output(), dict.fromkeys(obs.PANELS, 0.0))
    p.scores.update(overrides)
    p.joint = bool(p.scores["B_direct"] and p.scores["C_direct"])
    return p


class ParetoTests(unittest.TestCase):
    def test_strict_improvement_on_each_axis_dominates_and_ties_survive(self):
        for axis in obs.AXES:
            with self.subTest(axis=axis):
                worse = point(**{axis: point().scores[axis] - 1 if axis in obs.MAXIMIZE else 1})
                self.assertEqual(analysis.frontier({"a": point(), "b": worse, "c": point()}), {"a", "c"})

    def test_tradeoffs_remain_and_incomplete_point_cannot_dominate(self):
        points = {0: point(B_para=2), 1: point(C_para=2), 2: point(far_kl=None)}
        self.assertEqual(analysis.frontier(points), {0, 1})

    def test_baseline_cost_then_boost_then_gain_over_joint_prefix_only(self):
        points = {(1, 0): point(C_direct=0), (1, .25): point(),
                  (1.25, 0): point(), (.75, 0): point(C_para=0)}
        s = analysis.select(points, LIMITS)
        self.assertEqual(s["baseline"], (.75, 0))
        self.assertEqual(s["constrained"], (1.25, 0))

    def test_decimal_tie_prefers_no_boost_for_both_selectors(self):
        points = {(.65, .05): point(), (.60, 0): point()}
        self.assertEqual(min(points, key=obs.historical_cost), (.65, .05))
        result = analysis.select(points, LIMITS)
        self.assertEqual(result["baseline"], (.60, 0))
        self.assertEqual(result["constrained"], (.60, 0))

    def test_dominated_cheapest_point_can_be_feasible(self):
        s = analysis.select({(1, 0): point(B_para=1), (.5, .25): point()}, LIMITS)
        self.assertEqual(s["baseline"], (1, 0))
        self.assertEqual(s["constrained"], (.5, .25))
        self.assertEqual(s["observed_dominators_of_baseline"], [(.5, .25)])

    def test_invalid_policy_is_rejected(self):
        for change in ({"min_C_para": 4}, {"min_B_para": False}, {"max_far_kl": float("nan")},
                       {"max_lang_kl": -1}, {"extra": 1}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                analysis.validate_limits({**LIMITS, **change})

    def test_no_relaxation_and_no_claim_when_joint_unmeasured(self):
        stages = {(1, 0): point(C_para=0)}
        self.assertEqual(analysis.select(stages, LIMITS)["status"], "abstain")
        stages[.5, 0] = point(far_kl=None)
        stages[.75, 0] = point()
        selected = analysis.select(stages, LIMITS)
        self.assertEqual(selected["status"], "unresolved")
        self.assertEqual(selected["observed_pick"], (.75, 0))
        self.assertIsNone(selected["constrained"])
        stages[.5, 0] = point(B_direct=0, far_kl=None)
        self.assertEqual(analysis.select(stages, LIMITS)["constrained"], (.75, 0))

    def test_inclusive_budgets_and_each_failure(self):
        limits = dict(B_para=1, C_para=1, geo_changed=5, lang_changed=5, far_changed=4,
                      geo_kl=2, lang_kl=2, far_kl=.02)
        self.assertTrue(analysis.eligible(point(**limits), LIMITS))
        for name in limits:
            with self.subTest(name=name):
                bad = 0 if name in obs.MAXIMIZE else limits[name] + 1e-6
                self.assertFalse(analysis.eligible(point(**{**limits, name: bad}), LIMITS))

    def test_gain_matching_is_order_independent_and_never_pools_cells(self):
        cells = {("primary", "editor", "one", "C"): {
            "stale": {(1, 0): point(), (.5, 0): point(B_direct=0)},
            "fresh": {(.5, 0): point(B_direct=0), (1, 0): point()},
        }, ("primary", "editor", "two", "C"): {
            "stale": {(1, 0): point(B_para=1)}, "fresh": {(1, 0): point(B_para=2)},
        }}
        summary, _ = analysis.analyze(cells, LIMITS)
        self.assertEqual(summary["joint_by_gain"], {"11": 2, "00": 1, "10": 0, "01": 0})
        self.assertEqual(summary["same_gain"]["axes"]["B_para"]["wins"], [0, 2, 1])
        self.assertEqual(summary["cases"][1]["fresh"]["pooled_front"], 1)
        self.assertEqual(summary["cases"][1]["stale"]["pooled_front"], 0)
        self.assertEqual(summary["cases"][1]["stale"]["front"], 1)
        cells["primary", "editor", "two", "C"]["stale"].clear()
        with self.assertRaisesRegex(ValueError, "mismatched gains"):
            analysis.analyze(cells, LIMITS)

    def test_empty_comparison_does_not_report_zero_kl(self):
        comparison = analysis.compare([(point(), None)])
        self.assertEqual(comparison["n"], 0)
        self.assertEqual(comparison["axes"]["far_kl"]["values"], [None, None])


class ObservationTests(unittest.TestCase):
    def test_reappearance_and_whole_words(self):
        before, after = output(), output()
        after["text"].update(A=" A!", B=" Bx", C_para2=" Cz")
        p = obs.score(TARGETS, before, after, {})
        self.assertEqual((p.scores["A_return"], p.scores["B_direct"], p.scores["C_para"]), (1, 0, 2))
        self.assertIsNone(p.scores["far_kl"])
        prior = obs.score(TARGETS, after, after, {})
        self.assertEqual(prior.scores["A_return"], 0)
        after["text"].update(B=" B.")
        prior = obs.score(TARGETS, after, after, dict.fromkeys(obs.PANELS, 0.0))
        self.assertFalse(analysis.eligible(prior, LIMITS))  # A persisted, even without a new return.

    def test_pair_masks_compare_entire_tokens_against_each_own_before(self):
        points = []
        for index, flipped in enumerate(((1, 2), (1, 3))):
            before = output()
            before["ids"]["far0"][-1] += index
            after = deepcopy(before)
            for i in flipped:
                after["ids"][f"far{i}"][-1] += 1
            points.append(obs.score(TARGETS, before, after, dict.fromkeys(obs.PANELS, .1)))
        comp = analysis.compare([points])
        self.assertEqual(comp["change_masks"]["far"], {"00": 9, "01": 1, "10": 1, "11": 1})
        self.assertEqual(comp["axes"]["far_changed"]["values"], [2, 2])

    def test_unconfirmed_screen_is_not_a_word_prefix(self):
        b = output()
        rec = {"before": {k: {"ids": seq, "text": b["text"].get(k), "prefix": k != "A"}
                          for k, seq in b["ids"].items()},
               "scale_only": None, "scale_and_boost": None,
               "grid": [{"C_gain": .5, "B_boost": 0, "joint_prefix": False,
                         "screen": {k: {"first_token": True} for k in "BC"}}]}
        p = obs.saved_points(rec, "stale", TARGETS, {(.5, 0)})[.5, 0]
        self.assertFalse(p.joint)
        self.assertEqual(p.screen, (True, True))
        self.assertTrue(all(v is None for v in p.scores.values()))
        rec["grid"].append(rec["grid"][0])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            obs.saved_points(rec, "stale", TARGETS, {(.5, 0)})

    def test_continuations_must_reach_budget_or_stop_at_first_eos(self):
        before, after = output(), output()
        for seq in ([50256], [1, 50256], [1, 2, 3, 4, 5, 50256]):
            after["ids"]["geo2"] = seq
            obs.score(TARGETS, before, after, {})
        for seq in ([], [783], [1] * 5, [50256, 1, 2, 3, 4, 5], [50256, 50256], [1] * 7):
            with self.subTest(seq=seq), self.assertRaisesRegex(ValueError, "invalid continuation"):
                after["ids"]["geo2"] = seq
                obs.score(TARGETS, before, after, {})

    def test_device_panel_median_and_invalid_measurements(self):
        kl = dict.fromkeys(obs.PROBES, .01)
        kl.update({f"geo{i}": i for i in range(6)})
        sample = {**output(), "kl": kl, "C_gain": 1, "B_boost": 0}
        record = {"points": [sample], "before": output()}
        expected = {(1, 0): None}
        p = obs.device_points(record, TARGETS, expected)[1, 0]
        self.assertEqual(p.scores["geo_kl"], 2.5)
        for bad in (float("nan"), float("inf"), -.1, None, True):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid KL"):
                kl["geo0"] = bad
                obs.device_points(record, TARGETS, expected)
        del kl["geo0"]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            obs.device_points(record, TARGETS, expected)


class FrozenRegression(unittest.TestCase):
    def test_saved_device_analysis_rebuilds_without_torch(self):
        folder = obs.POLICY.parent
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "analysis"
            report = analysis.run(obs.ARCHIVE, folder / "device", obs.POLICY, out)
            for name in ("summary.json", "candidates.csv"):
                self.assertEqual(obs.digest(out / name), obs.digest(folder / "analysis" / name))
        self.assertTrue(report["matches_measurement_policy"])
        self.assertEqual(report["mps_primary"]["same_gain"]["n"], 432)
        self.assertEqual(report["mps_refinement"]["same_gain"]["n"], 143)
        self.assertEqual(report["mps_refinement"]["both_joint_same_gain"]["axes"]["C_para"]["values"],
                         [0, 20])

    def test_editor_specific_pairs_in_the_report(self):
        saved, targets = obs.load_archive(obs.ARCHIVE)
        device = obs.load_device(obs.POLICY.parent / "device", obs.ARCHIVE, saved, targets)
        for editor, n, near, far, b_hits in (
            ("rome", 39, [417, 462], [204, 189], [71, 98]),
            ("memit", 17, [181, 175], [91, 75], [35, 21]),
        ):
            cells = {key: arms for key, arms in device.items() if key[:2] == ("primary", editor)}
            summary, _ = analysis.analyze(cells, LIMITS)
            pairs = summary["both_joint_same_gain"]
            axes = pairs["axes"]
            self.assertEqual(pairs["n"], n)
            self.assertEqual([x + y for x, y in zip(axes["geo_changed"]["values"],
                                                    axes["lang_changed"]["values"], strict=True)], near)
            self.assertEqual(axes["far_changed"]["values"], far)
            self.assertEqual(axes["B_para"]["values"], b_hits)

    def test_saved_panels_and_post_hoc_separation(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "new"
            report = analysis.run(obs.ARCHIVE, None, obs.POLICY, out)
            with self.assertRaises(FileExistsError):
                analysis.run(obs.ARCHIVE, None, obs.POLICY, out)
        primary = report["saved_primary"]
        self.assertEqual([primary["coverage"][p]["complete"] for p in obs.PATHS], [24, 25])
        self.assertEqual([primary["coverage"][p]["baseline"] for p in obs.PATHS], [11, 12])
        self.assertEqual(primary["baseline"]["n"], 11)
        self.assertEqual(primary["baseline"]["change_masks"]["far"], {"11": 25, "10": 25, "01": 10, "00": 72})
        self.assertEqual(primary["baseline"]["axes"]["far_changed"]["values"], [50, 35])
        self.assertEqual(primary["constrained"]["n"], 0)
        refined = report["saved_refinement"]
        self.assertEqual(refined["cases"][0]["stale"]["baseline"], (.7, 0))
        self.assertEqual(refined["baseline"]["axes"]["C_para"]["values"], [0, 1])


if __name__ == "__main__":
    unittest.main()
