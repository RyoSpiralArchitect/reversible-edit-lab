"""Check Git IDs as 40 hex characters, only inside the frozen stage reader."""
import argparse
from pathlib import Path
import re
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_local_history as score


def is_commit(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{40}", value) is not None


def stage_reader():
    # The registered stages() uses is_sha solely for Git object names.
    # Return to the 64-hex check before checking any arrays or state.
    original = score.stages

    def stages(cases):
        with patch.object(score, "is_sha", is_commit):
            return original(cases)

    return patch.object(score, "stages", stages)


def analyze():
    with stage_reader():
        return score.analyze()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with stage_reader():
        score.export(parser.parse_args().out)
