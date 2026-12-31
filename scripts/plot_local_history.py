"""Descriptive B paraphrase counts at fixed geometry, no model imports."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/20270101_local_history"
ORDER = ["without_a", "boost", "radius", "parallel", "donor", "matched", "mirror", "replay"]
LABELS = ["Omit A", "Boost B", "Match total length", "Parallel only", "Other A", "Other A, matched",
          "Reflect", "Actual A"]
INK, FAINT, SEA, RUST = "#16304a", "#dce6ea", "#006e70", "#9d4929"


def plot(path):
    data = json.loads((OUT / "analysis/summary.json").read_text())["strata"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4))
    fig.subplots_adjust(left=.195, right=.985, bottom=.145, top=.79, wspace=.105)
    fig.text(.017, .923, "B paraphrases after adding C", fontsize=15, color=INK, weight="bold")
    fig.text(.017, .864, "Correct leading words on the exposed questions   /   ROME + MEMIT",
             fontsize=10, color=INK)
    for i, (ax, group, title) in enumerate(zip(axes, ("conflict", "nonconflict"),
                                                ("Same subject, conflicting A", "Different subjects"), strict=True)):
        totals = data[group]["totals"]
        n = totals["replay"]["n"] * 3
        ax.set_title(f"{title}   ·   {n} responses", fontsize=10, color=INK, weight="bold", loc="left")
        ax.set(xlim=(0, 1.16), ylim=(len(ORDER)-.48, -.52), xticks=[0, .25, .5, .75, 1],
               xticklabels=["0", "25%", "50%", "75%", "100%"], yticks=range(len(ORDER)),
               yticklabels=LABELS if not i else [""] * len(ORDER))
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(length=0, pad=5, colors=INK)
        for j, method in enumerate(ORDER):
            value = totals[method]["B_para"]
            color = SEA if method == "replay" else (RUST if method == "matched" else "#537287")
            ax.barh(j, 1, height=.54, color=FAINT)
            ax.barh(j, value/n, height=.54, color=color)
            ax.text(1.14, j, str(value), ha="right", va="center", color=color, weight="bold")
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    plot(parser.parse_args().out)
