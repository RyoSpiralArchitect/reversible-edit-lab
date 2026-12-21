"""Static Japanese figure of the preregistered paired rate differences."""
import argparse
import json
from math import ceil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle

INK, GRAY, LINE = "#172d44", "#4b6176", "#d9e3ed"
COLORS = ("#007a75", "#ae480d")
EDITORS = ("rome", "memit")
COLUMNS = [("near", 12, "近接の生成変化", "小さいほど元の生成を保持"),
           ("B_para", 3, "B の言い換え成功", "大きいほど B の保持に成功"),
           ("far_changed", 12, "遠隔の生成変化", "小さいほど元の生成を保持")]
ROWS = [("前回", "既知の対象・開発用の質問", "wording", "development", "all"),
        ("質問だけ変更", "既知の対象・未使用の質問", "wording", "matched", "all"),
        ("対象だけ変更", "新規の対象・開発用の質問", "new", "development", "all"),
        ("今回の主比較", "新規の対象・未使用の質問", "new", "matched", "all"),
        ("両編集器に共通の組", "主比較の対象と倍率をそろえる", "new", "matched", "common")]


def plot(summary, filename):
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    family = next((name for name in ("Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP", "Yu Gothic")
                   if name in fonts), None)
    if not family:
        raise RuntimeError("Install a Japanese sans-serif font, e.g. Noto Sans CJK JP.")
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(15, 8.2), facecolor="white")
    def text(x, y, s, size=11, color=INK, bold=False, align="left"):
        fig.text(x, y, s, ha=align, va="center", color=color, size=size, weight="bold" if bold else "normal")
    text(.033, .937, "B 差分の使い回しと再計算で、どのくらい差が出たか", 22, bold=True)
    text(.034, .88, "各指標の差 ＝ 使い回し − 再計算（ポイント）     ｜     左は再計算の値が大きく、右は使い回しの値が大きい", 12, GRAY)
    text(.033, .785, "比較条件", 11, GRAY)
    text(.215, .785, "編集器", 11, GRAY)
    text(.352, .785, "対象 / 組数", 11, GRAY, align="right")
    rows = []
    top, step = .738, .119
    for i, (title, subtitle, panel, name, kind) in enumerate(ROWS):
        mid = top - step * (i + .5)
        if i == 3:
            fig.add_artist(Rectangle((.02, mid - step / 2), .96, step, transform=fig.transFigure,
                                     color="#eaf4fb", lw=0, zorder=-5))
        fig.add_artist(plt.Line2D([.02, .98], [mid + step/2] * 2, color=LINE, lw=1, zorder=-2))
        text(.033, mid + .018, title, 12, bold=True)
        text(.033, mid - .019, subtitle, 9.5, GRAY)
        for j, editor in enumerate(EDITORS):
            r = summary[panel][name][kind][editor]
            rows.append(r)
            y = mid + (.021 if j == 0 else -.021)
            text(.215, y, editor.upper(), 11, COLORS[j], True)
            text(.352, y, f"{r['supported']} / {r['n']}", 11, align="right")
    for j, (axis, denom, title, subtitle) in enumerate(COLUMNS):
        x, w = .371 + .204 * j, .194
        text(x + w/2, .813, title, 13, bold=True, align="center")
        text(x + w/2, .777, subtitle, 10, GRAY, align="center")
        ax = fig.add_axes([x, top - len(ROWS) * step, w, len(ROWS) * step], facecolor="none")
        vals = [100 * r["pooled_delta"][axis] / (denom * r["n"]) if r["n"] else None for r in rows]
        bound = 5 * max(1, ceil(max((abs(v) for v in vals if v is not None), default=0) / 5))
        lim = bound * 1.65
        ax.set(xlim=(-lim, lim), ylim=(len(ROWS), 0))
        ax.axis("off")
        for t in (-bound, 0, bound):
            ax.axvline(t, color="#9bafbf" if t == 0 else LINE, lw=1 if t == 0 else .7, zorder=-1)
            ax.text(t, len(ROWS) + .14, f"{t:+}" if t else "0", ha="center", va="center", color=GRAY, size=9)
        for i, v in enumerate(vals):
            y = i // 2 + .5 + (-.021 if i % 2 == 0 else .021) / step
            if v is None:
                ax.text(0, y, "該当なし", color=GRAY, ha="center", va="center", size=10, backgroundcolor="white")
                continue
            ax.barh(y, v, height=.205, color=COLORS[i % 2])
            ax.text(v + (.042 if v >= 0 else -.042) * lim, y, f"{v:+.1f}" if v else "0.0",
                    ha="left" if v >= 0 else "right", va="center", color=INK, size=10)
    text(.033, .076, "対象は比較できた A・B・C のセット数。組数は同じ倍率で両経路とも B・C に直接成功した数。各組で近接と遠隔は各 12 問、B は 3 問。", 10, GRAY)
    text(.033, .04, "GPT-2  ／  2026 年 12 月 17 日     各経路で C 追加前と比べた生成の変化に正誤ラベルはない。倍率や質問の繰り返しは独立標本に数えない。", 10, GRAY)
    fig.savefig(filename, dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plot(json.loads(args.summary.read_text()), args.out)
