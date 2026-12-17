"""One-way CLI for prospective edit transfer. See docs/HOLDOUT_COMPILER.md."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import holdout_plan as plan
from holdout_ledger import build, selected, verify_lock
from reversal_design import (DEV, GRID, REF, ROOT, check, digest, encode, label, read, read_lines, save)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def original(path):
    """First introduction in this local Git history, even after a later recommit."""
    rel = str(path.relative_to(ROOT))
    commits = git("log", "--diff-filter=A", "--format=%H", "--", rel).splitlines()
    check(len(commits) == 1, "missing or repeated registration " + rel)
    commit = commits[0]
    check(git("rev-parse", commit + ":" + rel) == git("hash-object", rel)
          == git("rev-parse", "HEAD:" + rel), "modified after registration " + rel)
    return commit


def check_pins():
    check(digest(plan.CONTRACT) == "a226d682d14a9c57b3f35b68e5c3151a2665b3435741ec5492eb1fbd6ceb16d2",
          "PR 13 contract drift")
    check(digest(plan.POLICY) == "939e0e39c889a641f01a80419c404f0554ac7308bfc74c676308d7f55b4ea130",
          "PR 13 policy drift")


def provenance(spec):
    names = ("holdout_plan", "holdout_ledger", "run_holdout", "score_holdout", "run_reversal",
             "reversal_design", "audit_reversal", "analyze_reversal", "edit_c_observations",
             "analyze_edit_c_pareto", "audit_edit_c_followup", "edit_c_pilot", "measure_edit_c_grid",
             "factual_edit_chain", "prepare_factual_upstream")
    files = [spec, *plan.HISTORY, *(ROOT / "scripts" / (f + ".py") for f in names),
             *sorted((ROOT / "src/reversible_edit").glob("*.py"))]
    for folder in plan.earlier_runs(read(spec)):
        files.extend((folder / "manifest.json", folder / "sealed.json"))
    return {str(p.relative_to(ROOT)): digest(p) for p in files}


def verify_manifest(out, spec):
    check_pins()
    m = read(out / "manifest.json")
    check(m["id"] == out.name and m["inputs"] == provenance(spec), "source or fixture drift")
    check(encode(m["grid"]) == encode(GRID) and m["development"] == DEV, "design drift")
    return m


def utc():
    return datetime.now(timezone.utc).isoformat()


def isolate(vault):
    """Deny even accidental file access by the editor, search and locking processes."""
    if "--guarded" not in sys.argv:
        policy = "(version 1)(allow default)(deny file-read* file-write* (subpath " + json.dumps(str(vault.resolve())) + "))"
        os.execv("/usr/bin/sandbox-exec", ["sandbox-exec", "-p", policy, sys.executable,
                                          "-I", *sys.argv, "--guarded"])
    try:
        fd = os.open(vault / "prompts.json", os.O_RDONLY)
    except PermissionError:
        return
    os.close(fd)
    raise RuntimeError("unsealed prompts readable by search process")


@contextmanager
def worker(args, cache, cases):
    """Bind #14's pinned worker to this process's cases and private factor directory."""
    import run_reversal as engine
    torch = engine.torch
    check(torch.backends.mps.is_available() and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0",
          "MPS without fallback required")
    torch.set_num_threads(1)
    torch.manual_seed(7)
    torch.use_deterministic_algorithms(True)
    for folder, pins in ((args.model, REF["model_files"]), (args.upstream, REF["upstream_files"])):
        for f, h in pins.items():
            check(engine.chain.digest_file(folder / f) == h, "pin mismatch " + f)
    tok = engine.AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    old = engine.CACHE, engine.cases
    engine.CACHE, engine.cases = cache, lambda: cases
    try:
        yield engine, tok
    finally:
        engine.CACHE, engine.cases = old


def register(args, spec, out, vault):
    check_pins()
    check(not git("status", "--porcelain"), "commit the plan and code before registration")
    path = vault / "prompts.json"
    check(not path.is_symlink() and path.stat().st_nlink == 1, "bank must be a private regular file")
    check(git("check-ignore", str(path.relative_to(ROOT))), "keep the bank outside the tracked tree")
    with worker(args, None, {}) as (engine, tok):
        design, _ = plan.compile_plan(read(spec), read(path), tok)
        inputs = provenance(spec)
        m = dict(id=out.name, registered=utc(), commit=git("rev-parse", "HEAD"),
                 contract_revision="251951a8fd8e475e37acfa604102fec02c32d6cb",
                 inputs=inputs, runtime=engine.runtime(), seed=7, stimulus_seed=read(spec)["seed"],
                 pins={k: REF[k] for k in ("model", "model_revision", "model_files", "upstream_commit",
                                            "upstream_files", "hparams", "calibration", "contexts", "covariance")},
                 execution="CPU FP32 edits and assembly, MPS FP32 eager, KL(pre||post) CPU FP64 nats",
                 decode="6 greedy tokens or EOS, right padded, whole word prefix",
                 policy=read(plan.POLICY), bank_sha256=digest(path), **design)
    out.mkdir()
    save(out / "manifest.json", m)
    print(m["panels"], "bank", m["bank_sha256"], "excluded", len(m["assignment"]["rejected"]))


def timed_wait(cache, arm, out):
    start = time.monotonic()
    path = cache / (label(arm) + ".json")
    while not path.is_file():
        check(time.monotonic() - start < 900 and not (out / "prepare.failed.json").exists(), "no producer")
        time.sleep(1)
    return read(path)


def verify_text(row, tok):
    for p in [row["before"], *row["points"]]:
        check(p["text"] == {k: tok.decode(p["ids"][k]) for k in row["targets"]}, "token mismatch")


def search(args, engine, tok, out, cache, m):
    """Only new cases use live inference. Historical choices are fixed at the primary grid."""
    reader = engine.Reader(args, tok)
    historical = {tuple(r["arm"]): r for r in read_lines(plan.PAST / "development.jsonl")}
    with (out / "development.jsonl").open("x") as stream, (out / "rollback.jsonl").open("x") as logs:
        for arm in plan.arms(m["cases"]):
            c = m["cases"][arm[0]]
            info = timed_wait(cache, arm, out)
            if c["panel"] == "new":
                info, row = reader.measure(arm, c, DEV, GRID)
            else:
                row = historical[arm]
            verify_text(row, tok)
            engine.record(logs, info)
            engine.record(stream, row)
            print("recorded", label(arm), row["source"], flush=True)


    save(out / "search.finished.json", {f: digest(out / f) for f in ("development.jsonl", "rollback.jsonl")})


def lock(out, m):
    check(read(out / "search.finished.json") == {f: digest(out / f) for f in ("development.jsonl", "rollback.jsonl")},
          "search output changed")
    data = build(out, m)
    save(out / "ledger.json", data)
    save(out / "lock.json", dict(utc=utc(), ledger=plan.fingerprint(data),
                                  file_sha256=digest(out / "ledger.json")))
    verify_lock(out, m)
    print("locked", len(data["decisions"]), "decisions")


def locked(out, m, registration):
    revisions = {original(out / f) for f in ("development.jsonl", "rollback.jsonl", "ledger.json", "lock.json", "search.finished.json")}
    check(len(revisions) == 1 and registration not in revisions, "separate ledger commit required")
    git("merge-base", "--is-ancestor", registration, next(iter(revisions)))
    check(read(out / "lock.json")["file_sha256"] == digest(out / "ledger.json"), "ledger checksum")
    return verify_lock(out, m)


def evaluate(args, engine, tok, out, cache, m, registration, vault):
    ledger = locked(out, m, registration)
    reader = engine.Reader(args, tok)
    # Verify all and only selected endpoints before the first read of the held-out bank.
    for arm in plan.arms(m["cases"]):
        entry = ledger["arms"][label(arm)]
        if selected(entry):
            info, before, compose = engine.rebuild(arm, reader.base)
            check(engine.sha(before) == entry["pre"] and info["updates"] == entry["updates"], "input drift")
            for pick in entry["choices"].values():
                if pick:
                    check(engine.sha(compose(*pick["dose"])) == pick["state"], "selected state drift")
    path = vault / "prompts.json"
    check(digest(path) == m["bank_sha256"], "sealed bytes changed")
    bank = read(path)
    design, envelope = plan.compile_plan(read(args.plan), bank, tok)
    check(all(encode(m[k]) == encode(v) for k, v in design.items()), "rendered bank or plan drift")
    save(out / "sealed.json", envelope)
    with (out / "evaluation.jsonl").open("x") as stream:
        for arm in plan.arms(m["cases"]):
            entry = ledger["arms"][label(arm)]
            doses = selected(entry)
            if doses:
                _, row = reader.measure(arm, m["cases"][arm[0]], bank, doses, frozen=entry)
                verify_text(row, tok)
                engine.record(stream, row)
            print("evaluated", label(arm), len(doses), flush=True)


    save(out / "evaluation.finished.json", {f: digest(out / f) for f in
                                            ("manifest.json", "ledger.json", "sealed.json", "evaluation.jsonl")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("compile", "prepare", "search", "lock", "evaluate"))
    parser.add_argument("--model", type=Path)
    parser.add_argument("--upstream", type=Path, default=ROOT / "work/upstream")
    parser.add_argument("--plan", type=Path, default=plan.PLAN)
    parser.add_argument("--guarded", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.model_dir = args.model
    args.plan = args.plan.resolve()
    out, local = plan.locations(read(args.plan))
    vault, cache = local / "vault", local / "factors"
    if args.step == "compile":
        return register(args, args.plan, out, vault)
    if args.step != "evaluate":
        isolate(vault)
    registration = original(out / "manifest.json")
    m = verify_manifest(out, args.plan)
    check(git("rev-parse", registration + "^") == m["commit"], "wrong pre-registration commit")
    check(not list(out.glob("*.failed.json")) and not (out / "sealed.json").exists(), "retired run")
    if args.step != "evaluate":
        check(not (out / "lock.json").exists(), "locked run")
    # Exclusive one-shot markers prevent races and replay after an interrupted evaluation.
    save(out / (args.step + ".started.json"), dict(utc=utc(), registration=registration))
    try:
        if args.step == "lock":
            return lock(out, m)
        with worker(args, cache, m["cases"]) as (engine, tok):
            check(engine.runtime() == m["runtime"], "runtime drift")
            if args.step == "prepare":
                engine.prepare(args, tok)
            elif args.step == "search":
                search(args, engine, tok, out, cache, m)
            else:
                evaluate(args, engine, tok, out, cache, m, registration, vault)
    except BaseException as e:
        save(out / (args.step + ".failed.json"), dict(utc=utc(), error=type(e).__name__, reason=str(e)[:250]))
        raise


if __name__ == "__main__":
    main()
