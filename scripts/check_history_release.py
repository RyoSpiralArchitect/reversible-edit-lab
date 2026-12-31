"""Check local provenance and, optionally, re-decode every measurement with the pinned tokenizer."""
import argparse
from datetime import datetime
import hashlib
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_history as h
import one_pass_plan as p
import run_native_history as run
from reuse_tools import check, digest, prior, read, read_lines
from reversal_design import REF
from tabulate_local_history import analyze
from audit_native_history import audit


def matched_bound(s):
    """The difference of two perpendicular components of length q is at most 2q."""
    q = math.sqrt(max(0., s["a"]**2 - s["projection"]**2))
    check(0 <= s["error"] <= 2*q + 1e-8*max(1., s["a"]), "impossible matched displacement")


def additional_checks():
    rows = read_lines(h.OUT / "write.jsonl")
    columns = [z for r in rows for z in r["variants"]["matched"]["geometry"].values()]
    check(len(columns) == 96, "missing matched layer")
    for z in columns:
        matched_bound(z)
    states = [r["clean"]["state"] for r in read_lines(h.OUT / "evaluate.jsonl")]
    states += [r["variants"][m][k] for r in rows for m in ("without_a", "replay") for k in ("pre", "state")]
    return dict(matched_layers=len(columns), checks=len(states), distinct=len(set(states)))


def compare_protocols():
    a, b = read(h.OUT / "registration.json"), read(h.REG)
    before, after = a["protocol"].copy(), b["protocol"].copy()
    old, new = before.pop("sources"), after.pop("sources")
    check(before == after and a["runtime"] == b["runtime"], "interventions changed")
    changed = {k for k in old if new.get(k) != old[k]}
    check(changed == {"scripts/" + m + ".py" for m in ("run_local_history", "local_history",
                                                        "score_local_history")}, "amendment scope")
    check(not (set(old) - set(new)), "dropped source")
    return old, new


def check_recovery():
    compare_protocols()
    initial = h.OUT / "initial"
    saved = initial / "prepare.jsonl"
    stop = read(initial / "interruption.json")
    original, = read_lines(saved)
    start = read(h.OUT / "prepare.started.json")
    check(stop["completed"] == 1 and stop["error"] == "ValueError: precision"
          and stop["next_arm"] == ["transfer-ds1", "memit"]
          and original["arm"] == ["transfer-ds1", "rome"]
          and stop["prepared_files"] == {"transfer-ds1.rome.npz": original["inputs"]}
          and digest(saved) == stop["prefix_sha256"], "interruption receipt")
    if start["resume_first"]:
        check((h.OUT / "prepare.jsonl").read_bytes().startswith(saved.read_bytes()), "changed prefix")
    times = [read(h.OUT / "registration.json")["utc"], read(initial / "prepare.started.json")["utc"],
             stop["utc"], read(h.REG)["utc"], start["utc"]]
    parsed = [datetime.fromisoformat(t) for t in times]
    check(all(x < y for x, y in zip(parsed, parsed[1:])), "unexpected recovery order")
    return start["resume_first"]


def check_git():
    """Only for the published history with both original registrations."""
    first = h.OUT / "registration.json"
    initial = h.OUT / "initial"
    old, new = compare_protocols()
    for path, sources in ((first, old), (h.REG, new)):
        commit = prior.original(path)
        parent = prior.git("rev-parse", commit + "^")
        check(parent == read(path)["commit"], "registration ancestry")
        for rel, expected in sources.items():
            import subprocess
            data = subprocess.check_output(["git", "show", parent + ":" + rel], cwd=p.ROOT)
            check(hashlib.sha256(data).hexdigest() == expected, "source version " + rel)
    stopped = prior.original(initial / "interruption.json")
    check(prior.git("rev-parse", stopped + "^") == prior.original(first)
          == read(initial / "interruption.json")["commit"] == read(initial / "prepare.started.json")["commit"]
          and prior.original(initial / "prepare.jsonl") == prior.original(initial / "prepare.started.json")
          == stopped and prior.git("rev-parse", read(h.REG)["commit"] + "^") == stopped,
          "interruption ancestry")
    for folder, steps, previous in ((h.OUT, h.STAGES, prior.original(h.REG)),
                                    (run.OUT, run.STEPS, prior.original(run.OUT / "DESIGN.md"))):
        for step in steps:
            path = folder / (step + ".jsonl")
            begin, end = [folder / f"{step}.{s}.json" for s in ("started", "finished")]
            commit = prior.original(path)
            check(prior.git("rev-parse", commit + "^") == previous == read(begin)["commit"]
                  and prior.original(begin) == prior.original(end) == commit, "stage ancestry " + step)
            previous = commit
    return True


def decode(model):
    from transformers import AutoTokenizer
    for name, value in REF["model_files"].items():
        check(digest(model / name) == value, "wrong local model " + name)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    total = 0
    for row in read_lines(h.OUT / "evaluate.jsonl"):
        for z in [row["clean"], *row["pre"].values(), *row["points"].values()]:
            text = {**z["text"], **z["controls"]}
            check({k: tok.decode(ids) for k, ids in z["ids"].items()} == text, "token mismatch")
            total += len(text)
    check(total == 48 * 19 * 57, "incomplete decoding")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-history", action="store_true")
    parser.add_argument("--model", type=Path)
    opt = parser.parse_args()
    print("original prefix preserved", check_recovery())
    print("supplemental checks", additional_checks())
    result, rows = analyze()
    print("checked rows", len(rows), result["checks"])
    print("source-precision check", audit()[0]["all_hashes_match"])
    if opt.git_history:
        print("stage history", check_git())
    if opt.model is not None:
        print("decoded", decode(opt.model))
