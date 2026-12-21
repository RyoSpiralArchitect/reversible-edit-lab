import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from knowledge_guard import METHODS, PENALTY, normalize, protections


class Projection(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(116)
        self.k, self.x = rng.normal(size=(2, 32))
        self.b = rng.normal(size=(5, 32))
        self.near, self.far = rng.normal(size=(2, 6, 32))

    def test_compare_to_full_constrained_system(self):
        k, x, b = self.k, self.x, self.b
        keys, info = protections(k, b, x, self.near, self.far)
        self.assertEqual(tuple(keys), METHODS)
        for v in keys.values():
            np.testing.assert_allclose(b @ v, 0, atol=1e-10)
            self.assertAlmostEqual(x @ v, x @ k)
        a = normalize(np.vstack((self.near, self.far)), len(k))
        h = np.eye(len(k)) + PENALTY * a.T @ a
        eq = np.vstack((b, x))
        full = np.block([[h, eq.T], [eq, np.zeros((len(eq), len(eq)))]])
        exact = np.linalg.solve(full, np.r_[k, np.zeros(len(b)), x @ k])
        np.testing.assert_allclose(keys["mixed"], exact[:len(k)], atol=1e-11)
        np.testing.assert_allclose(a @ keys["hard"], 0, atol=1e-11)
        energy = info["energy"]
        self.assertLess(sum(energy["mixed"].values()), sum(energy["guard"].values()))

    def test_repeated_rows_scale_invariance_and_fail_closed(self):
        def run(near):
            return protections(self.k, np.vstack((self.b, self.b[0])), self.x, near, self.far)[0]
        self.assertFalse(np.allclose(run(self.near)["mixed"], run(self.near)["shuffled"]))
        for name, v in run(self.near).items():
            np.testing.assert_allclose(v, run(2 * self.near)[name], atol=1e-11)
        for data in (self.near * np.nan, self.near[:, 1:], self.near * 0, self.x[None, :]):
            with self.assertRaises(ValueError):
                run(data)
