import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from guard_b import METHODS, constrained_keys, variants


class TestGuard(unittest.TestCase):
    def setUp(self):
        random = np.random.default_rng(42)
        self.b = random.normal(size=(4, 17))
        self.x, self.k, self.noise = random.normal(size=(3, 17))
        self.other = random.normal(size=(3, 17))

    def test_constraints_and_matched_control(self):
        k, x, b = self.k, self.x, self.b
        keys, info = variants(k.copy(), np.vstack((b, b[0])), x, self.other)
        self.assertEqual(tuple(keys), METHODS)
        self.assertEqual(info, dict(b_rank=4, decoy_rank=3))
        v = self.noise[:7]
        for name in ("guard", "minimum", "null_b"):
            np.testing.assert_allclose(b @ np.outer(keys[name], v), 0, atol=1e-12)
        for name in ("guard", "minimum", "decoy"):
            np.testing.assert_allclose(x @ np.outer(keys[name], v), x @ np.outer(k, v))
        np.testing.assert_allclose(self.other @ keys["decoy"], 0, atol=1e-12)
        self.assertGreater(np.linalg.norm(b @ keys["decoy"]), 1e-3)
        self.assertNotAlmostEqual(x @ keys["null_b"], x @ k)
        self.assertAlmostEqual(np.linalg.norm(keys["norm"]), np.linalg.norm(keys["guard"]))
        np.testing.assert_array_equal(keys["native"], k)
        np.testing.assert_array_equal(keys["half"], 0.5 * k)

    def test_both_optima_against_independent_least_squares(self):
        k, x = self.k, self.x
        keys, _ = constrained_keys(k, self.b, x)
        a = np.vstack((self.b, x))
        rhs = np.r_[np.zeros(len(self.b)), x @ k]
        for method, base in (("minimum", np.zeros_like(k)), ("guard", k)):
            solution = base + np.linalg.lstsq(a, rhs - a @ base, rcond=None)[0]
            np.testing.assert_allclose(keys[method], solution, atol=1e-12)

    def test_reject_unsupported_span_and_nonfinite_data(self):
        for b, x in [(self.b, self.b[2]), (self.b, self.b[2] + 1e-13 * self.noise),
                     (self.b, self.x[:, None]), (self.b[:0], self.x),
                     (self.b * np.nan, self.x), (self.b * 0, self.x)]:
            with self.assertRaises(ValueError):
                constrained_keys(self.k, b, x)
