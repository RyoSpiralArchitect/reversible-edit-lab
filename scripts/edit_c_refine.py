"""Exploratory finer native-dose grid around the MEMIT reuse miss."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import edit_c_followup as probe
import edit_c_pilot as pilot

def main():
    pilot.PAIRS = [p for p in pilot.PAIRS if p["id"] == "conflicting_targets"]
    pilot.C_REQUESTS = {"same_relation": pilot.C_REQUESTS["same_relation"]}
    probe.GAINS = tuple(i / 1000 for i in range(575, 826, 25))
    probe.BOOSTS = tuple(i / 1000 for i in range(0, 301, 25))

    def refine(**kwargs):
        if kwargs["algorithm"] == "memit":
            probe.followup(**kwargs)

    pilot.main(refine)

if __name__ == "__main__":
    main()
