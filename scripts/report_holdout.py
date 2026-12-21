"""Descriptive readout of native coverage and held-out selection outcomes."""
import argparse
import csv
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from holdout_plan import EDITORS, PANELS_SIZE, PATHS, PLAN, SELECTORS, check, locations, read, read_lines
from audit_edit_c_followup import succeeds
from reversal_design import label, violations, LIMITS
from score_holdout import audit


def native_rows(cases, ledger, data, development):
    """No alternative inference. A native point outside the selections stays unobserved."""
    native_points = {}
    for r in development:
        point, = (z for z in r["points"] if z["C_gain"] == 1 and z["B_boost"] == 0)
        native_points[tuple(r["arm"])] = r["before"]["prefix"]["B"], point, r["targets"]["C"]
    for panel, editor, path in product(PANELS_SIZE, EDITORS, PATHS):
        direct = eligible = tested = passed = total = 0
        b_before = lost = lost_to_c = substituted = c_direct = over_near = b_after = 0
        for key, c in cases.items():
            if c["panel"] != panel:
                continue
            total += 1
            arm = key, editor, path
            entry = ledger["arms"][label(arm)]
            native, = (r for r in entry["eligibility"] if tuple(r["dose"]) == (1, 0))
            pre, post, c_target = native_points[arm]
            b_before += pre
            b_after += post["prefix"]["B"]
            lost += pre and not post["prefix"]["B"]
            c_direct += post["prefix"]["C"]
            c_here = succeeds({"text": post["text"]["B"]}, c_target)
            substituted += c_here
            lost_to_c += pre and not post["prefix"]["B"] and c_here
            over_near += not native["baseline"] and "near" in native["constrained"]
            direct += not native["baseline"]
            eligible += not native["constrained"]
            baseline = entry["choices"]["baseline"]
            observed = bool(baseline and tuple(baseline["dose"]) == (1, 0))
            check(observed == (not native["baseline"]), "native pass must have minimum direct cost")
            if observed:
                point = data[(*arm, "baseline")][1]
                check(point is not None, "missing native evaluation")
                tested += 1
                passed += not violations(point, LIMITS)
        yield dict(panel=panel, editor=editor, path=path, scheduled=total, development_joint=direct,
                   B_before=b_before, B_after=b_after, lost_B=lost, lost_B_to_C=lost_to_c, C_after=c_direct, B_starts_with_C=substituted,
                   joint_over_near=over_near, development_eligible=eligible, selected_native=tested, observed_pass=passed,
                   native_untested=total - tested)


def figure(report, output):
    from plot_reversal import INK, GRAY, LINE, Rectangle, font_manager, plt
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Hiragino Sans", "Noto Sans CJK JP", "Noto Sans JP", "Yu Gothic") if f in fonts), None)
    if not font:
        raise RuntimeError("Install a Japanese sans-serif font")
    plt.rcParams.update({"font.family": font})
    fig = plt.figure(figsize=(14, 7.3), facecolor="white")
    colors = ("#00766a", "#b65122", "#dce6ee")
    def text(x, y, s, size=11, color=INK, bold=False, align="left"):
        fig.text(x, y, s, ha=align, va="center", color=color, size=size, weight="bold" if bold else "normal")
    def rect(x, y, w, h, color):
        fig.add_artist(Rectangle((x, y-h/2), w, h, transform=fig.transFigure, color=color, lw=0))
    text(.033, .929, "選んだ倍率は、未使用の質問でも全基準を通ったか", 22, bold=True)
    text(.034, .861, "各マスは 1 対象。方式ごとに予定した全対象を数える。", 12, GRAY)
    for x, color, desc in zip((.558, .675, .873), colors, ("合格", "選択したが不合格", "見送り"), strict=True):
        rect(x, .863, .013, .025, color)
        text(x+.019, .863, desc, 11)
    text(.034, .764, "編集器", 11, GRAY)
    text(.135, .764, "B の経路", 11, GRAY)
    text(.245, .764, "選択方式", 11, GRAY)
    for x, title in ((.365, "新規編集   96 判定"), (.685, "既知の編集・新しい質問   48 判定")):
        text(x, .764, title, 13, bold=True)
        text(x+.277, .764, "合格", 11, GRAY, align="right")
    for j, (e, p) in enumerate(product(EDITORS, PATHS)):
        mid = .649 - j * .143
        rect(.03, mid+.0715, .94, .0014, LINE)
        text(.034, mid, e.upper(), 12, bold=True)
        text(.135, mid, "使い回し" if p == "stale" else "再計算", 12)
        for i, s in enumerate(SELECTORS):
            y = mid + (.032 if i == 0 else -.032)
            text(.245, y, "直接のみ" if i == 0 else "制約付き")
            for x, panel in ((.365, "new"), (.685, "wording")):
                c = report[panel][e]["counts"][p][s]
                n, k = c["scheduled"], c["passed"]
                check(c["technically_missing"] == 0 and k <= c["selected"] <= n, "incomplete figure")
                width = .209 / n
                for pos in range(n):
                    rect(x+pos*width, y, width-.0018, .039,
                         colors[0 if pos < k else 1 if pos < c["selected"] else 2])
                text(x+.277, y, f"{k} / {n}", 11, bold=True, align="right")
    rect(.03, .148, .94, .0014, LINE)
    text(.034, .096, "各行の内訳を色ごとに整列。列の位置は同一の対象を表さない。直接質問は再確認用で、言い換えと対照質問は選択後に初めて評価した。", 10, GRAY)
    text(.034, .052, "GPT-2   ／   2026 年 12 月 18 日      合格には B・C の直接成功と言い換え、旧 A の不出現、近接・遠隔の変化数と KL の全条件を求めた。", 10, GRAY)
    fig.savefig(output, dpi=135)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    ledger, data, report = audit(args.plan.resolve())
    out, _ = locations(read(args.plan))
    rows = list(native_rows(read(out / "manifest.json")["cases"], ledger, data, read_lines(out / "development.jsonl")))
    with args.csv.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if args.figure:
        figure(report, args.figure)


if __name__ == "__main__":
    main()
