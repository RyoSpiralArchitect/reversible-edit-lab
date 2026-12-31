"""Plot every paired B paraphrase after C. No model or private inputs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[1] / "results/20270101_history_twins"
INK, SLATE, SEA, RUST, FAINT, MID = "#152f45", "#436073", "#006e70", "#ad452a", "#edf2f4", "#aec6ce"


def plot(path):
    cases = json.loads((OUT / "registration.json").read_text())["protocol"]["cases"]
    with (OUT / "analysis/arms.csv").open() as f:
        cells = {(r["case"], r["editor"], r["method"]): r for r in csv.DictReader(f)}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(9.25, 4.9))
    fig.subplots_adjust(left=.195, right=.985, bottom=.17, top=.75, wspace=.135)
    fig.text(.028, .915, "When only the earlier city changes", color=INK, fontsize=16, weight="bold")
    fig.text(.028, .851, "B paraphrases after C    /    Actual history (replay) vs. same-subject swap (matched)",
             color=SLATE, fontsize=10.4)
    colors = {(1, 0): SEA, (0, 1): RUST, (1, 1): MID, (0, 0): FAINT}
    for x, color, label in zip((.028, .249, .479, .647), colors.values(),
                               ("Actual only", "Swapped only", "Both hit", "Both miss"), strict=True):
        fig.add_artist(Rectangle((x, .077), .017, .032, facecolor=color, edgecolor="#afc6ce", lw=.4,
                                 transform=fig.transFigure))
        if color in (SEA, RUST):
            fig.text(x+.0085, .093, "+" if color == SEA else "−", color="white",
                     ha="center", va="center", weight="bold", fontsize=9)
        fig.text(x+.024, .093, label, va="center", color=INK, fontsize=9.6)
    fig.text(.028, .028, "One square = one response. Two histories per country, three prompts per history.",
             fontsize=9, color=SLATE)
    for i, (ed, ax) in enumerate(zip(("rome", "memit"), axes, strict=True)):
        ax.set(xlim=(0, 9.1), ylim=(8, 0))
        ax.axis("off")
        label = dict(color=SLATE, ha="center", va="center", fontsize=9)
        ax.text(0, -.49, ed.upper(), fontsize=11, weight="bold", color=INK)
        ax.text(1.46, -.163, "History 1", **label)
        ax.text(4.93, -.163, "History 2", **label)
        ax.text(7.11, -.163, "Actual", **label)
        ax.text(8.49, -.163, "Swap", **label)
        for group in range(8):
            n, actual, swapped = 0, 0, 0
            for side in range(2):
                key = f"twin-{group+1:02d}-{side+1}"
                if not i and not side:
                    ax.text(-.18, group+.52, cases[key]["B"]["subject"], color=INK, ha="right", va="center")
                for q in range(3):
                    a, b = [int(cells[key, ed, m]["B_final" + str(q)]) for m in ("replay", "matched")]
                    actual += a
                    swapped += b
                    n += 1
                    ax.add_patch(Rectangle((q+side*3.47, group+.14), .93, .73,
                                           facecolor=colors[a, b], edgecolor="#c5d5dc" if not (a or b) else "none", lw=.46))
                    if a != b:
                        ax.text(q+side*3.47+.465, group+.5, "+" if a else "−", color="white",
                                fontsize=10, ha="center", va="center", weight="bold")
            ax.text(7.11, group+.53, f"{actual}/{n}", color=INK, ha="center", va="center", weight="bold")
            ax.text(8.49, group+.53, f"{swapped}/{n}", color=SLATE, ha="center", va="center")
    with path.open("xb") as f:
        fig.savefig(f, format="png", dpi=180, facecolor="white")
    plt.close(fig)


def rank_plot(rows, path):
    groups = (("twins", "New pairs"), ("conflicting_targets", "Prior conflicts"),
              ("different_subjects", "Prior, other country"), ("different_relations", "Prior, other relation"))
    from matplotlib.lines import Line2D
    palette = {"rome": (SEA, "o"), "memit": (RUST, "^")}
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 4, figsize=(8.5, 3.09))
    fig.subplots_adjust(left=.085, right=.985, bottom=.202, top=.751, wspace=.125)
    fig.text(.087, .908, "Old target rank in the token vocabulary", fontsize=12, weight="bold", color=INK)
    fig.legend(handles=[Line2D([], [], marker=m, ms=5, lw=0, color=c, label=e.upper())
                        for e, (c, m) in palette.items()], frameon=False, loc="upper right",
               ncol=2, bbox_to_anchor=(.992,.994), handlelength=1, columnspacing=1.5)
    for i, (ax, (group, title)) in enumerate(zip(axes, groups, strict=True)):
        selected = [r for r in rows if r["group"] == group]
        if len(selected) != (32 if not i else 16):
            raise ValueError("wrong group count")
        lo, hi = .57, 91000
        ticks = [1, 10, 100, 1000, 10000]
        labels = ["1", "10", "100", "1k", "10k"]
        ax.set(xscale="log", yscale="log", xlim=(lo,hi), ylim=(lo,hi), xticks=ticks, yticks=ticks,
               xticklabels=labels, yticklabels=labels if not i else [""]*len(ticks))
        ax.set_title(title + f" ({len(selected)})", loc="center", color=INK, fontsize=8.5, pad=6)
        ax.tick_params(which="both", length=0, labelcolor=SLATE, pad=3)
        ax.minorticks_off()
        ax.plot([lo,hi], [lo,hi], color=SLATE, lw=.8, ls=(0, (3,3)))
        ax.grid(lw=.5, color=FAINT)
        for side in ax.spines.values():
            side.set_color(MID)
        for r in selected:
            color, symbol = palette[r["editor"]]
            ax.scatter(int(r["response"]), int(r["residual"]), s=21, marker=symbol,
                       facecolor=color, alpha=.78, edgecolor="white", lw=.4, zorder=3)
    axes[0].set_ylabel("Rank after projection", color=INK, labelpad=5)
    fig.text(.53, .048, "Rank from stored response alone    /    Rank 1 is best on both axes",
             ha="center", color=INK, fontsize=8)
    fmt = path.suffix[1:]
    meta = {"Creator": "Reversible Edit Lab"}
    if fmt == "pdf":
        meta.update(CreationDate=None, ModDate=None)
    with path.open("xb") as f:
        fig.savefig(f, format=fmt, facecolor="white", dpi=180, metadata=meta)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ranks", action="store_true", help="plot the old-target vocabulary ranks instead")
    opt = parser.parse_args()
    if opt.ranks:
        with (OUT / "analysis/ranks.csv").open() as f:
            rank_plot(list(csv.DictReader(f)), opt.out)
    else:
        plot(opt.out)
