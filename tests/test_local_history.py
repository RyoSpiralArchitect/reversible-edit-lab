"""Geometry, protocol and decision tests on synthetic arrays and frozen inputs."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import local_history as h
import one_pass_plan as p
import score_local_history as score
from reuse_tools import read, read_lines


class GeometryTest(unittest.TestCase):
    def test_different_directions_same_radii(self):
        a, b, d = (np.array(x, dtype=float) for x in ((-3, 4, 0), (5, 0, 0), (0, 0, -2)))
        expected = dict(without_a=b, boost=[10, 0, 0], radius=[np.sqrt(20), 0, 0],
                        parallel=[2, 0, 0], donor=[5, 0, -5], matched=[2, 0, -4],
                        mirror=[2, -4, 0], replay=[2, 4, 0])
        for method in h.METHODS:
            value, stats = h.intervene(method, a, b, d)
            np.testing.assert_allclose(value, expected[method])
            with self.assertRaises(ValueError):
                h.validate_geometry(method, dict(stats, result=stats["result"] + 1))

    def test_matching_random_vectors(self):
        rng = np.random.default_rng(42)
        for _ in range(50):
            a, b, d = rng.normal(size=(3, 24))
            for method in h.METHODS:
                value, stats = h.intervene(method, a, b, d)
                if method in ("matched", "mirror", "replay"):
                    self.assertAlmostEqual(np.linalg.norm(value), np.linalg.norm(a + b))
                    self.assertAlmostEqual((value-b) @ b, a @ b)
                    self.assertAlmostEqual(np.linalg.norm(value-b), np.linalg.norm(a))

    def test_no_fallback_direction(self):
        i, j, k = np.eye(3)
        for d in (i, k * 0, k * np.nan):
            with self.assertRaises(ValueError):
                h.intervene("matched", j, i, d)
        with self.assertRaises(ValueError):
            h.intervene("selected", i, j, k)

    def test_memo_bypasses_a_and_preserves_c_response(self):
        u, v = np.ones((3, 1)), np.ones((768, 1), dtype=np.float32)
        b = {"layer": (u, v)}
        c = {"layer": (u, 2 * v)}
        memo = {"layer": np.arange(768, dtype=np.float32)}
        original = h.ctx.targets

        def fake(engine, reader, request, b, c, a):
            self.assertIsNone(a)
            out, other = h.ctx.targets(None, b["layer"], c["layer"], None, np.ones(3))
            np.testing.assert_array_equal(out, memo["layer"])
            np.testing.assert_array_equal(other, 9*v[:, 0])
            return {}, {}, {}

        with patch.object(h, "replay", fake):
            h.write_one(None, None, {}, "memo", b, c, memo=memo)
            with self.assertRaisesRegex(ValueError, "must not consume A"):
                h.write_one(None, None, {}, "memo", b, c, memo=memo, a=b)
        self.assertIs(original, h.ctx.targets)

    def test_swap_is_involutive_and_stratified(self):
        cases = read(p.MANIFEST)["cases"]
        mapping = h.donors(cases)
        self.assertEqual(len(mapping), 24)
        for name, other in mapping.items():
            self.assertNotEqual(name, other)
            self.assertEqual(mapping[other], name)
            self.assertEqual(p.panel(name), p.panel(other))
            for key in ("pair", "relation"):
                self.assertEqual(cases[name][key], cases[other][key])
        with self.assertRaises(ValueError):
            h.donors(dict(list(cases.items())[1:]))


class HistoryScoreTest(unittest.TestCase):
    def test_numeric_storage_tracks_actual_source_types(self):
        self.assertEqual(h.payload("rome"), dict(A=15360, BC=30720, memo=3072))
        self.assertEqual(h.payload("memit"), dict(A=92160, BC=184320, memo=9216))

    def test_all_nine_contrasts_required_and_drift_withholds(self):
        controls = {m: {"B_final": {"delta": 1}} for m in h.PRIMARY}
        groups = {g: {"replay_vs": deepcopy(controls)} for g in ("wording", "novel", "conflict")}
        checks = dict(reference_state_misses=0, reference_sequence_misses=0,
                      memo_state_misses=0, memo_sequence_misses=0)
        self.assertTrue(score.decide(groups, checks, 0.)["directional_prediction"])
        for k in checks:
            changed = score.decide(groups, {**checks, k: 1}, 0.)
            if k.startswith("memo"):
                self.assertFalse(changed["memo_equal"])
                self.assertTrue(changed["directional_prediction"])
            else:
                self.assertIsNone(changed["directional_prediction"])
        self.assertIsNone(score.decide(groups, checks, 2e-6)["directional_prediction"])
        groups["conflict"]["replay_vs"]["matched"]["B_final"]["delta"] = 0
        self.assertFalse(score.decide(groups, checks, 0.)["directional_prediction"])

    def test_reject_wrong_sibling_and_missing_pass(self):
        arm = ("transfer-ds1", "rome")
        prep = dict(source="1"*64, inputs="0"*64, payload=dict(A=15360, BC=30720, memo=3072),
                    batch=list(h.SHAPE))
        compact = dict(sources=dict(memo_file=prep["inputs"]), factors="3"*64, variants={"memo": {}})
        full = dict(sources=dict(recipient=prep["source"], sibling="2"*64), factors="4"*64,
                    variants=dict.fromkeys(h.METHODS))
        score.validate_sources(arm, prep, compact, full, "1"*64, "2"*64)
        with self.assertRaises(ValueError):
            score.validate_sources(arm, prep, compact, full, "1"*64, "1"*64)
        lock = read_lines(p.LOCK)[0]["variants"]["replay"]
        lock.update(geometry={n: {} for n in h.layers("rome")})
        score.validate_lock("memo", lock, h.layers("rome"))
        lock["calls"]["forward"] += 1
        with self.assertRaises(ValueError):
            score.validate_lock("memo", lock, h.layers("rome"))

    def test_pairing_not_difference_of_totals(self):
        rows = [dict(case="x", editor="rome", method=m, joint=1, both=0, B_direct=1, C_direct=1,
                     **{k+str(i): int(i == j) for i in range(3) for k in ("B_pre", "B_final", "C_final")})
                for m, j in [("without_a", 1), ("replay", 2)]]
        self.assertEqual(score.paired_scores(rows, "without_a")["B_final"],
                         dict(n=3, gained=1, lost=1, delta=0))
        with self.assertRaises(ValueError):
            score.paired_scores(rows + rows[:1], "without_a")
