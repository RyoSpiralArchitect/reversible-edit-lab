"""Synthetic counterfactuals and independent checks of the B / C write."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_reuse
import diagnose_reuse as diag
import reuse_write as writer
import reuse_context as context


def matrix(pair):
    return pair[0] @ pair[1].T


class ReuseTest(unittest.TestCase):
    def setUp(self):
        g = np.random.default_rng(411)
        self.a, self.b, self.c = [(g.normal(size=(48, 1)), g.normal(size=(8, 1))) for _ in range(3)]
        self.B, self.C, self.near, self.far = g.normal(size=(4, 7, 48))
        self.rows = (self.B, 4, self.C, 3, self.near, self.far)

    def test_swaps_keep_advertised_scales_and_coordinates(self):
        x = self.B[4]
        methods, _ = diag.alternatives(self.b, self.c, self.a, x)
        np.testing.assert_array_equal(matrix(methods["fs"]), self.c[0] @ self.b[1].T)
        np.testing.assert_array_equal(matrix(methods["sf"]), self.b[0] @ self.c[1].T)
        for key, direction, radius in (("direction", self.c, self.b), ("radius", self.b, self.c)):
            self.assertAlmostEqual(diag.cosine(methods[key][1], direction[1]), 1)
            self.assertAlmostEqual(np.linalg.norm(methods[key][1]), np.linalg.norm(radius[1]))
        self.assertAlmostEqual(diag.cosine(methods["orthogonal"][1], self.a[1]), 0)
        np.testing.assert_allclose(x @ matrix(methods["transport"]), x @ (matrix(self.a) + matrix(self.b)))

    def test_transport_invariant_to_rank_one_rescaling(self):
        ref = writer.layer("compact", self.a, self.b, self.c, self.rows)

        def scale(pair, factor):
            return pair[0] * factor, pair[1] / factor

        observed = writer.layer("compact", scale(self.a, 5), scale(self.b, -.1), scale(self.c, 2), self.rows)
        for expected, actual in zip(ref, observed):
            np.testing.assert_allclose(matrix(expected), matrix(actual), atol=1e-12)

    def test_response_targets_and_exclusions(self):
        x, y = self.B[4], self.C[3]
        for rule, (carry_b, carry_c, separate, subjects, _) in writer.RULES.items():
            b, c = map(matrix, writer.layer(rule, self.a, self.b, self.c, self.rows))
            expected = matrix(self.b) + (matrix(self.a) if carry_b else 0)
            np.testing.assert_allclose(x @ b, x @ expected, atol=1e-11)
            np.testing.assert_allclose(self.B[:-1] @ c, 0, atol=1e-11)
            if carry_c:
                np.testing.assert_allclose(y @ (b + c), y @ (matrix(self.b) + matrix(self.c)), atol=1e-11)
            else:
                np.testing.assert_allclose(y @ c, y @ matrix(self.c), atol=1e-11)
            if separate:
                np.testing.assert_allclose(self.C[:-1] @ b, 0, atol=1e-11)
            if subjects:
                np.testing.assert_allclose(np.delete(self.B, 4, 0) @ b, 0, atol=1e-11)
                np.testing.assert_allclose(np.delete(self.C, 3, 0) @ c, 0, atol=1e-11)
                np.testing.assert_allclose(self.B @ c, 0, atol=1e-11)
                np.testing.assert_allclose(self.C @ b, 0, atol=1e-11)

    def test_compact_is_minimum_in_ridge_metric(self):
        b, _ = writer.layer("compact", self.a, self.b, self.c, self.rows)
        z = np.vstack((self.near, self.far))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        a = np.vstack((self.B, self.C))
        h = np.eye(48) + 8 * z.T @ z
        rhs = np.zeros(62)
        rhs[48 + 4] = self.B[4] @ self.b[0][:, 0]
        expected = np.linalg.solve(np.block([[h, a.T], [a, np.zeros((14, 14))]]), rhs)
        np.testing.assert_allclose(b[0][:, 0], expected[:48], atol=1e-12)

    def test_fail_infeasible_without_fallback(self):
        self.C[3] = self.B[4]
        with self.assertRaises(ValueError):
            writer.layer("separate", self.a, self.b, self.c, self.rows)
        with self.assertRaises(ValueError):
            writer.shifted(self.b, np.zeros(48), np.ones(8))
        with self.assertRaises(ValueError):
            diag.alternatives(self.a, self.b, self.c, self.B[4] * np.nan)

    def test_simultaneous_routing_with_repeated_causal_prefixes(self):
        x = np.vstack((self.B, self.C))
        target = np.eye(14, 2)
        z = np.vstack((self.near, self.far))
        for penalty in (8., 128.):
            w = context.routing(np.vstack((x, x[0])), np.vstack((target, target[0])), z, penalty)
            unit = z / np.linalg.norm(z, axis=1, keepdims=True)
            h = np.eye(48) + penalty * unit.T @ unit
            expected = np.linalg.solve(np.block([[h, x.T], [x, np.zeros((14, 14))]]),
                                       np.vstack((np.zeros((48, 2)), target)))
            np.testing.assert_allclose(w, expected[:48], atol=1e-12)
        with self.assertRaises(ValueError):
            context.routing(np.vstack((x, x[0])), np.vstack((target, target[1])), z, 8.)

    def test_joint_context_uses_only_two_value_directions(self):
        seq = [self.B, self.C, *np.split(self.near[:6], 6)]
        x, t = context.system(seq, [4, 3] + [0] * 6, True)
        w = context.routing(x, t, self.far, 8.)
        delta = w @ np.vstack(context.targets(self.a, self.b, self.c, self.B[4], self.C[3]))
        self.assertLessEqual(np.linalg.matrix_rank(delta), 2)
        realized = x @ delta
        np.testing.assert_allclose(realized[4], self.B[4] @ (matrix(self.a) + matrix(self.b)))
        np.testing.assert_allclose(realized[10], self.C[3] @ (matrix(self.b) + matrix(self.c)))
        np.testing.assert_allclose(realized[-6:-3], np.tile(realized[4], (3, 1)))
        np.testing.assert_allclose(realized[-3:], np.tile(realized[10], (3, 1)))

    def test_archive_matches_unchanged_references(self):
        summary = analyze_reuse.analyze()
        self.assertEqual(summary, diag.read(diag.OUT / "summary.json"))
        self.assertEqual(summary["endpoint_mismatches"], {"labels": 0, "sequences": 0})
        for row in summary["all"]["effects"].values():
            for m, result in row.items():
                self.assertEqual(result["para"] - row["ss"]["para"], result["gained"] - result["lost"])
