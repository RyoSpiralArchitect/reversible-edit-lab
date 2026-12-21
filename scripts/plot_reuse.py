"""Figures for the mechanism study and the independent replay, from archived data."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from plot_reversal import INK, GRAY, LINE, Rectangle, font_manager, plt
from reversal_design import read, read_lines, ROOT

DEV = ROOT / "results/20261221_reuse_diagnosis"
STUDY = ROOT / "results/20261221_single_pass"
GREEN = "#00766a"
BLUE = "#466ca5"
ORANGE = "#bd5523"


def figure(title, subtitle, height):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ("Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP", "Yu Gothic")
                 if name in fonts), None)
    if not font:
        raise RuntimeError("A Japanese font is required")
    plt.rcParams.update({"font.family": font, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(14, height), facecolor="white")

    def text(x, y, s, size=11, color=INK, bold=False, align="left"):
        fig.text(x, y, s, ha=align, va="center", color=color, size=size, weight="bold" if bold else "normal")

    def rect(x, y, w, h, color):
        fig.add_artist(Rectangle((x, y-h/2), w, h, transform=fig.transFigure, color=color, lw=0))

    text(.04, .945, title, 19, bold=True)
    text(.04, .882, subtitle, 11, GRAY)
    rect(.04, .84, .92, .002, LINE)
    return fig, text, rect


def mechanism():
    rows = read_lines(ROOT / "results/20261221_bc_protection/observations.jsonl")
    totals = read(DEV / "summary.json")["all"]["effects"]["1"]
    fig, text, rect = figure("B の言い換えは、なぜ使い回しで崩れたか",
                             "GPT-2　/　既知の12組 × ROME・MEMIT　/　C を入れる前の B を比較。公開済みの質問による診断", 7.7)
    text(.04, .787, "保護前後の先頭トークンの余裕", 13, bold=True)
    text(.04, .733, "使い回し", 11, ORANGE, True)
    text(.129, .733, "再計算", 11, BLUE, True)
    text(.209, .733, "各72件。斜線より下は余裕が縮小", 10, GRAY)
    ax = fig.add_axes((.091, .252, .323, .42))
    values = {}
    for path in ("fresh", "stale"):
        values[path] = np.array([[r["pre"][b]["first"][f"B_para{i}"]["margin"] for b in "01"]
                                 for r in rows if r["arm"][2] == path for i in range(3)])
    vals = np.vstack(list(values.values()))
    limits = (np.floor(vals.min() - .2), np.ceil(vals.max() + .2))
    ax.set(xlim=limits, ylim=limits)
    ax.axhline(0, color=GRAY, lw=.9)
    ax.axvline(0, color=GRAY, lw=.9)
    ax.plot(limits, limits, color="#8d9aad", ls="--", lw=1.1)
    for path, c in (("fresh", BLUE), ("stale", ORANGE)):
        a = values[path]
        ax.scatter(a[:, 0], a[:, 1], color=c, s=24, edgecolors="white", linewidths=.35, alpha=.77)
    for spine in ax.spines.values():
        spine.set_color(LINE)
    ax.set_xlabel("保護前の対数確率差", color=INK, labelpad=5)
    ax.set_ylabel("保護後の対数確率差", color=INK, labelpad=4)
    ax.tick_params(colors=GRAY, labelsize=10)
    text(.04, .131, "保護前の中央値　　使い回し  +0.008　　再計算  +4.061", 10, INK, True)
    text(.04, .086, "余裕は目標と最大競合の対数確率差。正なら先頭で勝つ。", 10, GRAY)
    text(.488, .787, "保護した B の差分を入れ替えた結果", 13, bold=True)
    text(.488, .727, "書き込む内容", 10, GRAY)
    for x, name in ((.695, "言い換え / 72"), (.855, "直接 / 24"), (.936, "旧 A / 24")):
        text(x, .727, name, 10, GRAY, align="center")
    labels = [("ss", "使い回し"), ("fs", "入力キーのみ再計算側"), ("radius", "出力の長さのみ再計算側"),
              ("direction", "出力の方向のみ再計算側"), ("sf", "出力全体を再計算側"), ("ff", "再計算"),
              ("orthogonal", "A 方向を除去"), ("full_A", "A 全体を復元"), ("transport", "B 主語での A の作用を移す")]
    for j, (key, name) in enumerate(labels):
        y = .665 - .06 * j
        row = totals[key]
        color = GREEN if key == "transport" else ORANGE if key == "ss" else BLUE if j < 6 else "#708195"
        if j in (0, 6):
            rect(.487, y + .032, .474, .0015, LINE)
        text(.488, y, name, 10, color if key in ("ss", "transport") else INK, key in ("ss", "transport"))
        rect(.649, y, .115, .022, "#e9eff4")
        rect(.649, y, .115 * row["para"] / 72, .022, color)
        text(.797, y, str(row["para"]), 11, color, True, "right")
        text(.855, y, str(row["direct"]), 11, INK, True, "center")
        text(.936, y, str(row["old_A"]), 11, ORANGE if row["old_A"] else GRAY, True, "center")
    text(.488, .109, "単語境界まで採点。旧 A は別の聞き方で再出現した件数。", 10, GRAY)
    text(.488, .066, "使い回しのまま A の作用を移すと 72/72。直接は 23/24。", 10, GREEN, True)
    return fig


def prospective():
    summary = read(STUDY / "analysis/summary.json")
    fig, text, rect = figure("保存済み差分のワンパス再利用は、新しい対象でも通るか",
                             "各パネル12組 × ROME・MEMIT　/　両パネルで未使用の同じ質問を使用　/　全方式を重みの確定後に一度だけ採点",
                             8.15)
    labels = [("guard", "従来の使い回し"), ("without_a", "A の作用を外す"),
              ("replay", "A の作用を移す"), ("fresh", "B と C を再計算")]
    columns = [("joint", "直接両立", 24), ("B_para", "B 言い換え", 72), ("C_para", "C 言い換え", 72),
               ("passed", "C 直前基準", 24), ("chain_passed", "未編集基準", 24)]
    for j, (group, title) in enumerate((("wording", "既知の対象"), ("novel", "新規の対象"))):
        y = .783 - .337 * j
        text(.04, y, title, 13, bold=True)
        for i, (_, name, n) in enumerate(columns):
            text(.222 + i * .15, y, f"{name} / {n}", 10, INK, True)
        for h, (m, label) in enumerate(labels):
            yy = y - .066 - h * .059
            data = summary[group]["all"]["totals"][m]
            color = GREEN if m == "replay" else BLUE if m == "fresh" else ORANGE if m == "without_a" else "#667989"
            if m == "replay":
                rect(.033, yy, .929, .05, "#edf7f4")
            text(.04, yy, label, 11, color, m == "replay")
            for i, (metric, _, n) in enumerate(columns):
                x = .222 + i * .15
                v = data[metric]
                rect(x, yy, .085, .021, "#e8eef2")
                if v:
                    rect(x, yy, .085 * v / n, .021, color)
                text(x + .118, yy, str(v), 12, color, True, "right")
        rect(.04, y - .285, .92, .0014, LINE)
    text(.04, .117, "従来方式は B への C の流入を防ぐ guard。他の3方式は同じ書き込み規則で、履歴と A の作用だけを替えた。", 10, GRAY)
    text(.04, .075, "右2列は診断基準の合格数。直接成功・各言い換え1件以上・旧 A の不出現に加え、各起点からの生成変化と KL を判定。", 10, GRAY)
    text(.04, .033, "ワンパスは差分を再利用する段階。履歴の学習は別途必要。", 10, INK, True)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prospective", action="store_true")
    args = parser.parse_args()
    plot = prospective() if args.prospective else mechanism()
    plot.savefig(args.out, dpi=125)
    plt.close(plot)
