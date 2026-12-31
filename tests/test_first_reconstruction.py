import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reconstruct_first as f
from audit_first_reconstruction import compare


class TestFirstReconstruction(unittest.TestCase):
    def setUp(self):
        self.x = np.array([-.5, 1., 0.])
        self.u = np.array([4., 1., 0.])
        self.v = np.array([.5, 2.])
        self.w = np.array([-1., 1.])
        self.base = np.zeros((3, 2), dtype=np.float32)

    def simulate(self, u, v):
        """Respond using both rank-one matrices directly."""
        r = self.x @ (np.outer(u, v) + np.outer(self.u, self.w))
        g, local, estimate = f.infer(self.x, self.u, self.w, r)
        self.assertEqual(g, -1.)
        np.testing.assert_array_equal(local, self.x @ np.outer(u, v))
        return compare(self.x, (u, v), (self.u, self.w), r, estimate, self.base)

    def test_equal_or_proportional_left_column(self):
        exact = self.simulate(self.u, self.v)
        self.assertEqual((exact["matrix_error"], exact["same_v"], exact["same_state"]), (0., 1, 1))
        scaled = self.simulate(2 * self.u, .5 * self.v)
        self.assertEqual((scaled["same_u"], scaled["same_v"], scaled["matrix_error"]), (0, 0, 0.))

    def test_same_response_cannot_fix_an_unobserved_direction(self):
        alt = self.u + np.array([0., 0., 3.])
        stats = self.simulate(alt, self.v)
        self.assertEqual((stats["local_error"], stats["same_u"], stats["unequal"]), (0., 0, 2))
        self.assertAlmostEqual(stats["lower_bound"], 3 / np.sqrt(26))
        self.assertAlmostEqual(stats["matrix_error"], stats["lower_bound"])

    def test_matrix_error_and_fp32_equality_are_different(self):
        u, v = self.u, self.v
        self.base.fill(1e9)
        stats = self.simulate(u + np.array([0., 0., 3.]), v)
        self.assertGreater(stats["matrix_error"], 0.1)
        self.assertEqual(stats["same_state"], 1)

    def test_zero_and_nonfinite_are_not_fitted(self):
        for x in (self.x * 0, np.full(3, np.nan), self.x*1e-12):
            with self.assertRaises(ValueError):
                f.infer(x, self.u, self.w, self.v)
        with self.assertRaises(ValueError):
            f.infer(self.x, self.u, self.w, self.v.astype(np.float32))

    def test_first_layer_requests_only(self):
        table = f.request_table()
        self.assertEqual(table, f.read(f.REQUESTS))
        self.assertEqual(sum(r["twin"] for r in table["order"]), 32)
        self.assertEqual(len({r["question"]["subject"] for r in table["order"]}), 32)
        self.assertTrue(all(set(r["question"]) == {"prompt", "subject"} for r in table["order"]))

    def test_rounding_is_not_a_free_parameter(self):
        u, v, w = [z.astype(np.float32) for z in (self.u, self.v, self.w)]
        r = (-v - w).astype(np.float32)
        with self.assertRaisesRegex(ValueError, "changed estimate"):
            compare(self.x, (u, v), (u, w), r, v+1, self.base)
        with self.assertRaisesRegex(ValueError, "original sum"):
            compare(self.x, (u, v+1), (u, w), r, v, self.base)
