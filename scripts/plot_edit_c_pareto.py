"""Render static figures from the model-free CSV and summary (optional matplotlib)."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch, Rectangle

INK, MUTED, RULE = "#182a40", "#486079", "#dce5ed"
COLORS = ("#00766e", "#dae3eb", "#b94f18")
LABELS = {
    "B_direct": "B direct", "C_direct": "C direct",
    "B_para": "B paraphrases", "C_para": "C paraphrases",
    "A_return": "Old A returns",
    "geo_changed": "Geography changes", "lang_changed": "Language changes",
    "far_changed": "Far changes",
    "geo_kl": "Geography KL", "lang_kl": "Language KL", "far_kl": "Far KL",
}


def comparison(summary, output):
    panels = (("Same gains", "same_gain"), ("Same gains, both pass B+C", "both_joint_same_gain"),
              ("Direct baseline per path", "baseline"))
    fig = plt.figure(figsize=(15, 7.6), facecolor="white")
    fig.text(.035, .915, "Which B path scores better on each objective?", size=22, weight="bold", color=INK)
    fig.text(.035, .86, "GPT-2   /   Primary grid   /   Each bar spans all matched pairs in its column.",
             size=12, color=MUTED)
    fig.legend(handles=[Patch(color=c, label=t) for c, t in zip(COLORS, ("Reuse", "Tie", "Recompute"))],
               loc="upper right", bbox_to_anchor=(.971, .944), ncol=3, frameon=False, fontsize=12,
               handlelength=1.15, columnspacing=1.25)
    for j, (title, mode) in enumerate(panels):
        data = summary[mode]
        n = data["n"]
        if not n:
            raise ValueError(f"empty comparison {mode}")
        ax = fig.add_axes([.19 + j * .27, .148, .246, .605])
        ax.set(xlim=(0, 1), ylim=(len(LABELS) - .5, -.5))
        ax.axis("off")
        ax.text(0, 1.095, title, transform=ax.transAxes, weight="bold", size=12, color=INK)
        ax.text(0, 1.04, f"{n} matched pairs", transform=ax.transAxes, color=MUTED, size=10)
        for i, (axis, label) in enumerate(LABELS.items()):
            counts = data["axes"][axis]["wins"]
            if sum(counts) != n:
                raise ValueError("inconsistent comparison denominator")
            if not j:
                ax.text(-.63, i, label, va="center", size=12, color=INK)
                ax.text(-.06, i, "↑" if i < 4 else "↓", va="center", size=13, color=MUTED)
            if i in (2, 4, 5, 8):
                ax.axhline(i - .5, color=RULE, lw=.85)
            left = 0
            for index, (count, color) in enumerate(zip(counts, COLORS)):
                width = .555 * count / n
                ax.barh(i, width, left=left, height=.44, color=color)
                left += width
                ax.text(.69 + .15 * index, i, str(count), color=MUTED if index == 1 else color,
                        ha="right", va="center", weight="bold", size=11)
    fig.text(.035, .081, "↑ More successes     ↓ Fewer returns or changed continuations, or lower median KL.     "
             "Counts read left to right as reuse / tie / recompute.", size=11, color=INK)
    fig.text(.035, .038, "The baseline may choose different gains. A changed continuation has no quality label. "
             "Cases and gains repeat. Source — MPS sweep, summary.json.", size=10, color=MUTED)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def refinement(rows, output):
    subset = [r for r in rows if r["source"] == "mps" and r["grid"] == "refinement"]
    xs = sorted({float(r["C_gain"]) for r in subset})
    ys = sorted({float(r["B_boost"]) for r in subset})
    fig, axes = plt.subplots(1, 2, figsize=(12, 8.4))
    fig.subplots_adjust(left=.088, right=.98, top=.785, bottom=.202, wspace=.19)
    fig.text(.04, .925, "The last case, one gain pair at a time", size=21, weight="bold", color=INK)
    fig.text(.04, .876, "Post hoc MEMIT grid   /   Spain → Tokyo and France → Lisbon   /   "
             "Numbers count C paraphrase hits out of three.", size=11.5, color=MUTED)
    fills = ("#fce1bf", "#b5e1e4", "#4884a1", "#123953")
    for ax, path, name in zip(axes, ("stale", "fresh"), ("Reuse B", "Recompute B"), strict=True):
        panel = [r for r in subset if r["path"] == path]
        if len(panel) != len(xs) * len(ys) or any(r["complete"] != "1" for r in panel):
            raise ValueError("expected a complete refinement")
        joint = sum(int(r["joint"]) for r in panel)
        ax.set_title(f"{name}    ·    {joint}/{len(panel)} direct B+C passes",
                     color=INK, loc="left", weight="bold", size=12, pad=13)
        for r in panel:
            x, y = xs.index(float(r["C_gain"])), ys.index(float(r["B_boost"]))
            para = int(r["C_para"])
            hit = r["joint"] == "1"
            color = fills[para] if hit else "#edf1f5"
            ax.add_patch(Rectangle((x - .48, y - .48), .96, .96, color=color, linewidth=0))
            if hit:
                ax.text(x, y, str(para), va="center", ha="center", weight="bold",
                        color=INK if para < 2 else "white", size=10)
            if r["front"] == "1":
                ax.scatter(x + .30, y + .28, s=12, color=INK if not hit or para < 2 else "white")
            if r["baseline"] == "1":
                ax.add_patch(Rectangle((x - .45, y - .45), .9, .9, fill=False, lw=2.5, ec="#9d3522"))
        ax.set(xticks=range(len(xs)), yticks=range(len(ys)),
               xticklabels=[f"{g:.3f}" for g in xs], yticklabels=[f"{h:.3f}" for h in ys],
               xlim=(-.5, len(xs) - .5), ylim=(-.5, len(ys) - .5))
        ax.tick_params(length=0, labelsize=9, colors=MUTED, pad=6)
        ax.set_xlabel("C gain", color=INK, labelpad=9)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Additional B gain", color=INK, labelpad=10)
    fig.text(.04, .085, "Gray cells fail direct B+C. A dot marks a point on that path’s 11-axis Pareto frontier. "
             "The red outline marks the direct baseline.", size=10.5, color=INK)
    fig.text(.04, .044, "One historical condition only. No pooling with the primary search. "
             "Source — MPS sweep, candidates.csv.", size=10, color=MUTED)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.analysis / "summary.json").read_text())
    with (args.analysis / "candidates.csv").open() as stream:
        points = list(csv.DictReader(stream))
    args.out.mkdir(parents=True, exist_ok=False)
    comparison(report["mps_primary"], args.out / "matched.png")
    refinement(points, args.out / "refinement.png")
