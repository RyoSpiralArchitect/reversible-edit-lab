"""Run #14's optional CPU replay checks on the compiler's new development grid."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import holdout_plan
import run_holdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=holdout_plan.PLAN)
    parser.add_argument("--guarded", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    out, local = holdout_plan.locations(holdout_plan.read(args.plan))
    run_holdout.isolate(local / "vault")
    m = run_holdout.verify_manifest(out, args.plan.resolve())
    import check_reversal_replay as replay
    # The published verification script pins module globals to the previous run.
    # Override only its input directories and case enumeration in this process.
    with patch.object(replay, "OUT", out), patch.object(replay.run, "CACHE", local / "factors"), \
            patch.object(replay, "arms", lambda: holdout_plan.arms(m["cases"])), \
            patch.object(sys, "argv", [sys.argv[0], str(args.model), "--development-only"]):
        replay.main()


if __name__ == "__main__":
    main()
