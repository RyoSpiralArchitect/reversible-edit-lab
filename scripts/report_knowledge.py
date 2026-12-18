"""Exploratory paired transitions and a Japanese figure, outside the fixed verdicts."""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_knowledge as audit
from reversal_design import check, save


def pairs(rows, fields):
    def index(method):
        return {tuple(r[k] for k in fields): r for r in rows if r["method"] == method}
    a, b = index("guard"), index("mixed")
    check(a.keys() == b.keys() and len(a) * len(audit.run.METHODS) == len(rows), "unpaired rows")
    return [(a[key], b[key]) for key in a]


def breakdown(tables):
    fields = ("case", "editor", "path")
    arms = pairs(tables["arms"], fields)
    result = {}
    for key in ("joint", "passed"):
        cells = Counter(str(a[key]) + str(b[key]) for a, b in arms)
        result[key] = {pair: cells[pair] for pair in ("00", "01", "10", "11")}
    result["passed_cases"] = {m: len({r["case"] for r in tables["arms"] if r["method"] == m and r["passed"]})
                              for m in ("guard", "mixed")}
    facts = pairs(tables["facts"], (*fields, "key"))
    for group in ("geo", "lang", "near", "far"):
        subset = [(a, b) for a, b in facts if a["key"].startswith(group) or group == a["group"]]
        check(all((a["clean"], a["eligible"]) == (b["clean"], b["eligible"]) for a, b in subset),
              "different eligibility")
        result[group] = {}
        for tag, rows in (("all", subset), ("clean_correct", [(a, b) for a, b in subset if a["clean"]])):
            result[group][tag] = dict(
                n=len(rows), distinct_questions=len({a["key"] for a, _ in rows}),
                pre_C=sum(a["eligible"] for a, _ in rows),
                guard_kept=sum(a["retained"] for a, _ in rows), mixed_kept=sum(b["retained"] for _, b in rows),
                mixed_only=sum(b["win"] for _, b in rows), guard_only=sum(b["loss"] for _, b in rows),
                guard_correct=sum(a["correct"] for a, _ in rows), mixed_correct=sum(b["correct"] for _, b in rows))
    return result


def plot(summary, extra, filename):
    from plot_reversal import INK, GRAY, LINE, Rectangle, font_manager, plt
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ("Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP", "Yu Gothic")
                 if name in fonts), None)
    if not font:
        raise RuntimeError("A Japanese font is required")
    plt.rcParams.update({"font.family": font})
    fig = plt.figure(figsize=(13, 6.7), facecolor="white")
    colors = ("#54718b", "#007669")

    def text(x, y, s, size=11, color=INK, bold=False, align="left"):
        fig.text(x, y, s, ha=align, va="center", color=color, size=size, weight="bold" if bold else "normal")

    def rect(x, y, w, h, color):
        fig.add_artist(Rectangle((x, y-h/2), w, h, transform=fig.transFigure, color=color, lw=0))

    text(.04, .936, "C を書いたあと、ほかの質問にも正答できるか", 20, bold=True)
    text(.04, .863, "GPT-2   /   12 組 × 2 編集器 × 2 経路　　両方式を同じ新しい質問で比較", 11, GRAY)
    for i, name in enumerate(("B だけ保護", "B と周辺の入力を保護")):
        x = .57 + i * .17
        rect(x, .863, .019, .018, colors[i])
        text(x + .026, .863, name, 11, colors[i], True)

    ref, mixed = summary["all"]["guard"], summary["all"]["mixed"]
    rows = [("首都の正答保持", "geo"), ("言語の正答保持", "lang"), ("遠隔の正答保持", "far"),
            ("B と C の直接両立", "joint"), ("C の言い換え成功", "C_para"), ("全基準合格", "passed")]
    for j, (title, key) in enumerate(rows):
        if j < 3:
            dt = extra[key]["all"]
            denom = dt["pre_C"]
            values = dt["guard_kept"], dt["mixed_kept"]
            sub = f"書き込み前の正答 {denom} 件中"
        else:
            denom = 144 if key == "C_para" else 48
            values = ref[key], mixed[key]
            sub = f"{denom} 件中"
        top = .751 - j * .109
        text(.04, top + .018, title, 12, bold=True)
        text(.04, top - .023, sub, 10, GRAY)
        for i, value in enumerate(values):
            y = top + .02 - .04 * i
            rect(.258, y, .49, .022, "#eaf0f4")
            rect(.258, y, .49 * value / denom, .022, colors[i])
            text(.837, y, f"{value} / {denom}", 11, colors[i], True, "right")
        change = values[1] - values[0]
        text(.946, top, f"{change:+d} 件" if change else "同数", 12,
             "#a74819" if change < 0 else colors[1] if change else GRAY, True, "right")
    rect(.04, .127, .916, .002, LINE)
    text(.04, .086, "上段は C を書く直前の正答だけを追跡。遠隔で正答があったのは 12 問中 3 問で、差がついたのは 1 問。", 10, GRAY)
    text(.04, .042, "全基準は diagnostic-v1。今回の事前判定には C の言い換えを減らさない条件もあり、総合は不合格。", 10, GRAY)
    fig.savefig(filename, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    summary, tables = audit.analyze()
    extra = breakdown(tables)
    save(args.out, extra)
    if args.figure:
        plot(summary, extra, args.figure)
