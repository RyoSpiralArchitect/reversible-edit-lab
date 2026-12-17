"""Model-free checks of the frozen pilot and both follow-up grids."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import audit_edit_c_followup as followup  # noqa: E402

ROOT = followup.ARCHIVE


class FollowupTests(unittest.TestCase):
    def test_archived_audit_is_reproducible(self):
        actual = subprocess.check_output([
            sys.executable, "-I", str(SCRIPTS / "audit_edit_c_followup.py"), str(ROOT),
            "--refinement", str(ROOT / "refinement"), "--verify-archive",
        ])
        self.assertEqual(actual, (ROOT / "FOLLOWUP-AUDIT.txt").read_bytes())

    def test_changed_unselected_joint_flag_fails_archive_check(self):
        key = "followup.jsonl"
        lines = (ROOT / key).read_bytes().splitlines(keepends=True)
        row = json.loads(lines[0])
        point, = [p for p in row["paths"]["stale"]["grid"]
                  if (p["C_gain"], p["B_boost"]) == (.5, .125)]
        self.assertTrue(point["joint_prefix"])
        point["joint_prefix"] = False
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / key
            path.write_bytes(b"".join(lines))
            followup.read_input(path, key, verify_archive=True)
            lines[0] = (json.dumps(row, ensure_ascii=False) + "\n").encode()
            path.write_bytes(b"".join(lines))
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                followup.read_input(path, key, verify_archive=True)

    def test_rerun_checks_do_not_depend_on_archived_hashes(self):
        for fault in ("probe", "target", "before", "undo", "path"):
            with self.subTest(fault=fault):
                rows = [json.loads(line) for line in (ROOT / "followup.jsonl").read_text().splitlines()]
                pilot = json.loads((ROOT / "results.json").read_text())
                if fault == "probe":
                    rows[0]["probes"]["A"] = rows[0]["probes"]["C"]
                elif fault == "target":
                    rows[0]["targets"]["C"] = " other"
                elif fault == "before":
                    a = rows[0]["paths"]["stale"]["before"]["A"]
                    a["prefix"] = not a["prefix"]
                elif fault == "undo":
                    pilot["rows"][0]["exact_undo_base_verified"] = False
                else:
                    del rows[0]["paths"]["fresh"]
                with self.assertRaises(AssertionError):
                    followup.audit(rows, json.loads((ROOT / "followup_protocol.json").read_text()),
                                   pilot, json.loads((ROOT / "protocol.json").read_text()))
