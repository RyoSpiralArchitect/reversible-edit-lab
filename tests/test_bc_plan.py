"""Mechanism and causal denominators, with no model or measured answers."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_bc as a
import bc_plan as p


class BCPlan(unittest.TestCase):
    def test_b_solution_with_independent_equality_solve(self):
        gen = np.random.default_rng(42)
        key, x = gen.normal(size=(2, 32))
        near, far = gen.normal(size=(2, 7, 32))
        y = p.protect_b(key, x, near, far)
        z = np.vstack((near, far))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        h = np.eye(len(x)) + 8 * z.T @ z
        full = np.block([[h, x[:, None]], [x[None, :], np.zeros((1, 1))]])
        expected = np.linalg.solve(full, np.r_[key, x @ key])[:-1]
        np.testing.assert_allclose(y, expected, atol=1e-12)
        self.assertAlmostEqual(x @ key, x @ y)
        self.assertLess(np.linalg.norm(z @ y), np.linalg.norm(z @ key))
        with self.assertRaises(ValueError):
            p.protect_b(key, x * 0, near, far)

    def test_no_credit_for_recovery_or_new_hits_as_continuous(self):
        restored = a.fixed_counts(1, 0, 1)
        self.assertEqual(restored["recovered"], 1)
        self.assertEqual(restored["continuous"], 0)
        new = a.fixed_counts(0, 1, 1)
        self.assertEqual(new["continuous"], 0)
        self.assertEqual(new["kept_from_pre"], 1)
        rows = [dict(key="q", **a.fixed_counts(i, j, k)) for i in range(2) for j in range(2) for k in range(2)]
        stats = a.facts_summary(rows)
        self.assertEqual((stats["clean"], stats["kept_final"], stats["continuous"]), (4, 2, 1))

    def test_pairs_not_totals(self):
        rows = [dict(id=i, cell=c, hit=int(x)) for i, mask in enumerate(("0101", "1010", "0001"))
                for c, x in zip(p.CELLS, mask)]
        r = a.paired(rows, ["hit"], ("id",))["hit"]
        self.assertEqual(r["00_10"], dict(gained=1, lost=1, delta=0))
        self.assertEqual(r["interaction"], 1)
        for bad in (rows[:-1], rows + rows[:1]):
            with self.assertRaises(ValueError):
                a.paired(bad, ["hit"], ("id",))

    def test_tradeoff_fails_gate_and_reference_drift_withholds(self):
        ref = dict(B_before=4, B_direct=4, C_direct=4, joint=4, B_para=6, C_para=7, A_present=0,
                   B_to_C=0, chain_passed=0, near=dict(continuous=1, clean=3, chain_changed=3),
                   far=dict(continuous=2, clean=4, chain_changed=2))
        both = deepcopy(ref)
        both["near"]["continuous"] += 1
        both["chain_passed"] += 1
        table = {"00": ref, "11": both}
        self.assertTrue(a.verdict(table, 0)["overall"])
        both["C_para"] -= 1
        self.assertFalse(a.verdict(table, 0)["overall"])
        self.assertIn("withheld", a.verdict(table, 1))
