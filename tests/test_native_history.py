"""Check the precision mechanism on tiny synthetic inputs, without torch."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_native_history as run
from audit_native_history import same


class NativeTest(unittest.TestCase):
    def test_precision_kept_before_rounding(self):
        def fake(engine, reader, template, subject, a, b):
            x = np.ones(1)
            v = run.h.response(a["layer"], x) + run.h.response(b["layer"], x)
            return {"layer": v.astype(np.float32)}

        for dtype in (np.float32, np.float64):
            u = np.ones((1, 1), dtype=dtype)
            a = {"layer": (u, u)}
            b = {"layer": (u, u * 2.**-26)}
            with patch.object(run.h, "compile_b", fake):
                request = dict(prompt="{}", subject="s")
                value = run.compile_native(None, None, request, a, b)["layer"]
                self.assertEqual(value.dtype, dtype)
                self.assertEqual(float(value[0]), float(dtype(1. + 2.**-26)))
                with self.assertRaises(ValueError):
                    run.compile_native(None, None, dict(request, C="other"), a, b)

    def test_no_other_inputs_or_downcasting_on_application(self):
        u, v = np.ones((1, 1)), np.ones((768, 1))
        factors = {"layer": (u, v)}

        def fake(engine, reader, requests, b, c):
            return run.h.ctx.targets(None, b["layer"], c["layer"], None, np.ones(1))

        with patch.object(run, "replay", fake):
            with self.assertRaisesRegex(ValueError, "precision"):
                run.apply_native(None, None, dict(B=1, C=2), factors, factors,
                                 {"layer": v[:, 0].astype(np.float32)})
            with self.assertRaisesRegex(ValueError, "invalid inputs"):
                run.apply_native(None, None, dict(A=0, B=1, C=2), factors, factors, {})

    def test_compare_bytes_rather_than_numerical_equality(self):
        x = np.array([0.0], dtype=np.float64)
        self.assertTrue(same(x, x.copy()))
        self.assertFalse(same(x, -x))
        self.assertFalse(same(x, x.astype(np.float32)))
        self.assertFalse(same(x, x[:, None]))
