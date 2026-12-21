"""Descriptive splits for the B/C comparison. These do not modify any gate."""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_bc as audit
from bc_plan import CELLS, GROUPS
from reversal_design import check, save


def split_counts(rows):
    results = {}
    for c in CELLS:
        selected = [z for z in rows if z["cell"] == c]
        known = [r for r in selected if r["clean"]]
        results[c] = dict(
            unique=len({r["key"] for r in known}), eligible=len(known),
            B=sum(r["kept_B"] for r in known), both=sum(r["continuous"] for r in known),
            final=sum(r["kept_final"] for r in known), correct=sum(r["final"] for r in selected),
            changed_with_hit=sum(r["chain_changed"] * r["final"] for r in known))
    return results


def describe(tables):
    arms, facts, edits = (tables[k] for k in ("arms", "facts", "edits"))
    split = {}
    for name in ("geo", "lang", "far"):
        for prefix in ("", "extra_"):
            key = prefix + name
            split[key] = split_counts([r for r in facts if r["key"].startswith(key)])
    for name in GROUPS:
        split[name + "_no14"] = split_counts([r for r in facts if r["group"] == name and not r["prior14"]])
    # Within either B condition use the common pre-C answer set. Report both
    # directions so a net gain cannot hide losses on different questions.
    c_only = {}
    for bit in "01":
        c_only[bit] = {}
        for group in GROUPS:
            rows = [r for r in facts if r["group"] == group and r["cell"].startswith(bit)]
            rows = {(r["case"], r["editor"], r["path"], r["key"], r["cell"][1]): r for r in rows}
            counts = Counter()
            for k, a in rows.items():
                if k[-1] == "1":
                    continue
                b = rows[k[:-1] + ("1",)]
                check(a["before"] == b["before"], "mismatched pre-C membership")
                if a["before"]:
                    counts[str(a["final"]) + str(b["final"])] += 1
            c_only[bit][group] = dict(n=sum(counts.values()), both=counts["11"], neither=counts["00"],
                                      gain=counts["01"], loss=counts["10"])
    detail = {}
    for cell in CELLS:
        group = [r for r in arms if r["cell"] == cell]
        paraphrases = [r for r in edits if r["cell"] == cell and r["key"].startswith("B_para")]
        detail[cell] = dict(
            joint_cases=len({r["case"] for r in group if r["joint"]}),
            passed_cases=len({r["case"] for r in group if r["passed"]}),
            chain_passed_cases=len({r["case"] for r in group if r["chain_passed"]}),
            B_para_gained_at_C=sum(not r["before"] and r["final"] for r in paraphrases),
            B_para_lost_at_C=sum(r["before"] and not r["final"] for r in paraphrases),
            chain_blockers_if_joint=dict(Counter(k for r in group if r["joint"]
                                                 for k in r["chain_failures"].split())))
    by_path = {}
    for path in ("stale", "fresh"):
        a, f, e = ([r for r in subset if r["path"] == path] for subset in (arms, facts, edits))
        result = audit.group_summary(a, f)
        transitions = {}
        for letter in "BC":
            changes = [r for r in e if r["key"].startswith(letter + "_para")]
            transitions[letter] = audit.paired(changes, ["before", "final"], ("case", "editor", "path", "key"))
        by_path[path] = dict(cells=result, paraphrases=transitions,
                             distinct_passed={c: len({r["case"] for r in a if r["cell"] == c and r["chain_passed"]})
                                              for c in CELLS})
    return dict(subsets=split, conditional_C=c_only, detail=detail, by_path=by_path)


def plot(report, filename):
    from plot_reversal import INK, GRAY, LINE, Rectangle, font_manager, plt
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in ("Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP", "Yu Gothic")
                 if name in fonts), None)
    if not font:
        raise RuntimeError("A Japanese font is required")
    plt.rcParams.update({"font.family": font})
    fig = plt.figure(figsize=(14, 7.3), facecolor="white")
    blue, green = "#55779c", "#007669"

    def text(x, y, s, size=11, color=INK, bold=False, align="left"):
        fig.text(x, y, s, ha=align, va="center", color=color, size=size, weight="bold" if bold else "normal")

    def rect(x, y, w, h, color):
        fig.add_artist(Rectangle((x, y-h/2), w, h, transform=fig.transFigure, color=color, lw=0))

    text(.035, .941, "周辺の知識を守るなら、B と C のどちらで保護をかけるか", 19, bold=True)
    text(.035, .876, "GPT-2   /   12 組 × 2 編集器 × 2 経路　　未編集時に正答した質問を追跡", 11, GRAY)
    for x, color, name in ((.605, blue, "B 後に正答"), (.753, green, "B 後も C 後も正答")):
        rect(x, .876, .019, .016, color)
        text(x + .026, .876, name, 11, color, True)
    values = report["all"]
    text(.035, .765, "周辺保護の段階", 11, bold=True)
    for x, group, title in ((.184, "near", "近接"), (.51, "far", "遠隔")):
        stats = values["00"][group]
        text(x, .792, title + "の正答保持", 12, bold=True)
        text(x, .748, f'{stats["questions"]} 問 × 48 条件  /  延べ {stats["clean"]} 件', 10, GRAY)
    text(.839, .792, "直接両立", 11, bold=True, align="center")
    text(.928, .792, "全段階", 11, bold=True, align="center")
    text(.839, .748, "48 件中", 10, GRAY, align="center")
    text(.928, .748, "合格 / 48", 10, GRAY, align="center")
    for j, (cell, name) in enumerate(zip(CELLS, ("なし", "B だけ", "C だけ", "B と C の両方"))):
        y = .639 - j * .128
        rect(.034, y + .064, .925, .0015, LINE)
        text(.035, y, name, 12, bold=True)
        for x, group in ((.184, "near"), (.51, "far")):
            s = values[cell][group]
            for i, (metric, color) in enumerate((("kept_B", blue), ("continuous", green))):
                yy = y + .024 - .048 * i
                rect(x, yy, .219, .023, "#eaf0f4")
                if s["clean"]:
                    rect(x, yy, .219 * s[metric] / s["clean"], .023, color)
                text(x + .265, yy, str(s[metric]) if s["clean"] else "—", 12, color, True, "right")
        for x, key in ((.839, "joint"), (.928, "chain_passed")):
            text(x, y, str(values[cell][key]), 15, INK, True, "center")
    rect(.034, .183, .925, .0015, LINE)
    text(.035, .133, "B で失い C で戻った正答は連続保持に含めない。全段階の合格は未編集状態を基準に diagnostic-v1 を適用。", 10, GRAY)
    text(.035, .085, "全条件で C の書き込み時には B の直接質問を保護。棒の長さは各列の分母に対する割合。", 10, GRAY)
    text(.035, .042, "出典　analysis/summary.json   ・   analysis/facts.csv", 9, GRAY)
    fig.savefig(filename, dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    summary, tables = audit.analyze()
    save(args.out, describe(tables))
    if args.figure:
        plot(summary, args.figure)
