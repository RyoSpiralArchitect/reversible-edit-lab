"""Small multiples of fixed direct and wording endpoints on the same edits."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_guard_b import analyze
from plot_reversal import INK, GRAY, LINE, Rectangle, font_manager, plt

NAMES = {"native": "元の C", "half": "C を半量", "guard": "B 保護 ＋ C 信号復元",
         "decoy": "別の質問を保護", "norm": "更新量だけ一致",
         "null_b": "B 保護のみ", "minimum": "最小ノルム"}
GREEN, RUST = "#00766a", "#b65122"


def plot(summary, filename):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ("Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP", "Yu Gothic")
                 if name in fonts), None)
    if not font:
        raise RuntimeError("A Japanese font is required")
    plt.rcParams.update({"font.family": font})
    fig = plt.figure(figsize=(14, 6.4), facecolor="white")

    def text(x, y, s, size=11, color=INK, bold=False, align="left"):
        fig.text(x, y, s, ha=align, va="center", color=color, size=size, weight="bold" if bold else "normal")

    def rect(x, y, width, height, color):
        fig.add_artist(Rectangle((x, y - height / 2), width, height, transform=fig.transFigure,
                                 color=color, lw=0))

    text(.035, .937, "C の書き込み方で、B の答えと周辺の生成はどう変わるか", 19, bold=True)
    text(.035, .872, "GPT-2   /   12 組 × ROME・MEMIT × 使い回し・再計算　　全方式で同じ 48 条件を測定", 11, GRAY)
    text(.035, .748, "書き込み方", 12, bold=True)
    cols = [
        ("dev", "B_lost_to_C", "B に C が出た", 42, RUST),
        ("dev", "C_direct", "C 成功", 48, GREEN),
        ("dev", "joint", "B・C 両立", 48, GREEN),
        ("wording", "B_para", "B 言い換え", 144, GREEN),
        ("wording", "C_para", "C 言い換え", 144, GREEN),
        ("wording", "near_changed", "近接変化", 576, RUST),
        ("wording", "passed", "全基準合格", 48, GREEN),
    ]
    text(.185, .814, "直接質問", 11, GRAY, True)
    text(.524, .814, "新しい言い換えと周辺質問を含む評価", 11, GRAY, True)
    rect(.185, .787, .311, .002, LINE)
    rect(.524, .787, .438, .002, LINE)
    for j, (_, _, name, denom, color) in enumerate(cols):
        x = .185 + .113 * j
        text(x, .745, name, 11, bold=True)
        text(x, .695, f"{denom} 件中", 10, GRAY)
    for i, (method, name) in enumerate(NAMES.items()):
        y = .620 - i * .078
        bold = method == "guard"
        if bold:
            rect(.025, y, .947, .073, "#e5f4f2")
        text(.035, y, name, 11, bold=bold)
        for j, (bank, metric, _, denom, color) in enumerate(cols):
            x = .185 + .113 * j
            value = summary[bank]["all"][method][metric]
            rect(x, y, .062, .016, LINE)
            rect(x, y, .062 * value / denom, .016, color)
            text(x + .094, y, str(value), 12, color, bold, "right")
    text(.035, .074, "「B に C が出た」は書き込み前に B が正解した 42 条件が対象。近接変化は元の生成との不一致で、誤答とは限らない。", 10, GRAY)
    text(.035, .03, "各棒はその列の分母に対する割合。全基準は diagnostic-v1。数値の出典は analysis/paired.csv。", 10, GRAY)
    fig.savefig(filename, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(analyze()[1], args.out)
