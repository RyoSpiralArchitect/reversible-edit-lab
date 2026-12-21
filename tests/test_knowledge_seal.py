from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_knowledge as k


class Separation(unittest.TestCase):
    def test_reject_calibration_questions(self):
        cases, _ = k.old.inputs()
        exposed = k.read(k.CALIBRATION)
        with self.assertRaisesRegex(ValueError, "control family"):
            k.seal(cases, dict(bank=exposed, answers={}, subjects=[]))
