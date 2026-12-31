"""Plot measured errors and the separate precision comparison from public records."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1] / "results/20270101_first_layer_reconstruction"
SEA, RED, INK, SLATE, LINE = "#006c70", "#b44120", "#152f45", "#456175", "#d9e5e9"


def draw(path):
    raw = json.loads((ROOT / "comparison.json").read_bytes())["rows"]
    alt = json.loads((ROOT / "response_precision.json").read_bytes())["summary"]
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9.2, "text.color": INK,
                         "pdf.fonttype": 42, "xtick.color": SLATE, "ytick.color": INK}):
        fig, (a, b) = plt.subplots(1, 2, gridspec_kw={"width_ratios": [2.4, 1]}, figsize=(8.7, 3.04))
        fig.subplots_adjust(left=.196, right=.985, bottom=.197, top=.756, wspace=.105)
        fig.text(.017, .906, "Relative error at the first edited layer", weight="bold", size=11)
        fig.text(.713, .906, "Identical FP32 layers", weight="bold", size=11)
        for i, (title, color) in enumerate((("At B’s subject", SEA), ("Full update", RED))):
            x = .019 + i * .171
            fig.add_artist(Rectangle((x, .813), .014, .039, transform=fig.transFigure, color=color))
            fig.text(x+.023, .832, title, size=9.4, va="center")
        a.set_xscale("log")
        a.set(xlim=(1e-17, 7), ylim=(3.53, -.53), yticks=range(4),
              xticks=[1e-16, 1e-12, 1e-8, 1e-4, 1],
              yticklabels=["Same  ·  ROME", "Same  ·  MEMIT", "Other  ·  ROME", "Other  ·  MEMIT"])
        a.tick_params(length=0, pad=6, labelsize=10)
        a.grid(axis="x", color=LINE, lw=.7)
        a.spines[:].set_visible(False)
        a.axhline(1.5, color=LINE, lw=.75)
        b.set(xlim=(0, 2), ylim=a.get_ylim())
        b.axis("off")
        for j, k in enumerate(("FP32 sum", "FP64 sum")):
            b.text(j+.5, -.8, k, size=9.3, va="center", ha="center")
        for i, (family, editor) in enumerate((("same", "rome"), ("same", "memit"),
                                              ("other", "rome"), ("other", "memit"))):
            rows = [r for r in raw if r["arm"][1] == editor
                    and (r["group"] in ("twins", "conflicting_targets")) == (family == "same")]
            for k, shift, color in (("local_error", -.179, SEA), ("matrix_error", .179, RED)):
                values = [r[k] for r in rows]
                a.plot([min(values), max(values)], [i+shift]*2, color=color, lw=2.2, zorder=2)
                a.scatter([min(values), max(values)], [i+shift]*2, s=22, color=color, lw=0, zorder=3)
            for j, mode in enumerate(("float32", "float64")):
                rec, = [r for r in alt if (r["group"], r["editor"], r["precision"]) == (family, editor, mode)]
                if rec["n"] != len(rows):
                    raise ValueError("precision coverage")
                hits = rec["same_state"]
                b.add_patch(Rectangle((j+.027, i-.446), .946, .892, lw=0,
                                      facecolor=SEA if hits else "#edf2f4"))
                b.text(j+.5, i, f"{hits}/{len(rows)}", color="white" if hits else INK,
                       weight="bold", va="center", ha="center", size=10.4)
        fig.text(.018, .029, "Same / Other refers to the subjects of A and B.    Ranges use a log scale."
                 "    Only the storage precision changes on the right.", color=SLATE, size=8.75)
        options = dict(metadata={"Creator": "Reversible Edit Lab", "CreationDate": None, "ModDate": None})
        fig.savefig(path, dpi=210, **(options if path.suffix.lower() == ".pdf" else {}))
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    draw(parser.parse_args().out)
