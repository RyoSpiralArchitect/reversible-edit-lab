"""Post-readout table adapter. The registered scorer and policy remain unchanged.

The legacy fact reducer adds all non-metadata columns. The registered tables
added two string identifiers that the old reducer did not know about. Extend
its metadata set solely for the duration of a single-threaded export.
"""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_bc
import score_one_pass


def metadata():
    return patch.object(analyze_bc, "META", analyze_bc.META | {"panel", "method"})


def analyze():
    with metadata():
        return score_one_pass.analyze()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with metadata():
        score_one_pass.export(parser.parse_args().out)
