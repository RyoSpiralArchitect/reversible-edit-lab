"""Cross the frame, marker and ending on immutable B and BC states."""
import argparse
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import one_pass_cache as cache
import one_pass_plan as p
from reuse_tools import add, bc, check, digest, label, old, prior, read, read_lines, subject_prompt, worker_args
from reversal_design import save
from run_one_pass import active

OUT = p.ROOT / "results/20261222_b_wording"
RAW = OUT / "observations.jsonl"
FRAMES = {"map": "On a map of {}", "guide": "In a guide to {}"}
MARKERS = ("star", "symbol")
ENDINGS = {"bare": "", "city": " the city of"}
GRID = tuple(product(FRAMES, MARKERS, ENDINGS))
REFERENCE = "map_star_bare"
REPEATS = {"B": "B", REFERENCE: "B_para0", "B_para1": "B_para1", "B_para2": "B_para2"}


def prompts(case, bank):
    original = bc.compiled(case, bank)[0]
    subject = case["B"]["subject"]
    out = {k: original[k] for k in ("B", "B_para1", "B_para2")}
    for frame, marker, end in GRID:
        key = "_".join((frame, marker, end))
        text = FRAMES[frame].format(subject) + f", the {marker} marking the capital points to" + ENDINGS[end]
        out[key] = text
    check(len(set(out.values())) == 11 and out[REFERENCE] == original["B_para0"], "template drift")
    return out


def encode(tok, case, bank):
    subject = case["B"]["subject"]
    texts = prompts(case, bank)
    encoded = {k: tok.encode(q, add_special_tokens=False) for k, q in texts.items()}
    spans, lengths = set(), set()
    for frame, marker in product(FRAMES, MARKERS):
        start = FRAMES[frame].split("{}")[0].rstrip()
        k = frame + "_" + marker
        a, b = encoded[k + "_bare"], encoded[k + "_city"]
        _, j = subject_prompt(tok, FRAMES[frame], subject)
        i = len(tok.encode(start, add_special_tokens=False))
        spans.add((i, j, tuple(a[i:j+1])))
        lengths.add(len(a))
        check(a == b[:len(a)] and tok.decode(b[len(a):]) == ENDINGS["city"]
              and tok.decode(a[:j+1]) == FRAMES[frame].format(subject)
              and tok.decode(a[i:j+1]) == " " + subject, "token alignment")
    check(len(spans) == len(lengths) == 1, "unmatched position")
    return encoded


def sources():
    files = [Path(__file__), OUT / "DESIGN.md", p.OUT / "SHA256SUMS"]
    for line in (p.OUT / "SHA256SUMS").read_text().splitlines():
        sha, f = line.split(maxsplit=1)
        check(digest(p.OUT / f) == sha, "one-pass archive drift " + f)
    return {f.name: digest(f) for f in files}


def probe(engine, reader, arm, case, bank, entry, clean):
    key = label(arm)
    encoded = encode(reader.tok, case, bank)
    token, = reader.tok.encode(case["B"]["target_new"]["str"], add_special_tokens=False)
    the, = reader.tok.encode(" the", add_special_tokens=False)
    check(the != token, "unexpected target")
    tags = [m + "/" + k + "/" for m in p.methods(arm[0]) for k in "BC"]
    pairs = cache.load(engine, p.LOCAL / "locked" / (key + ".npz"), entry["factors"], tags)

    def observe(weights, sha):
        old.load_state(reader, weights)
        check(active(engine, reader) == engine.sha(weights) == sha, "mutated state")
        point, lp = engine.generate(reader.gpu, reader.tok, encoded, encoded)
        point.update(state=sha, first={})
        for i, k in enumerate(encoded):
            top = lp[i].topk(2)
            index = int(top.indices[0].item() == token)
            other = top.indices[index].item()
            point["first"][k] = dict(target=lp[i, token].item(), the=lp[i, the].item(),
                                     other=other, competitor=reader.tok.decode([other]),
                                     other_lp=lp[i, other].item(),
                                     margin=(lp[i, token] - lp[i, other]).item())
        return point

    points = {"clean": observe(reader.base, clean)}
    for m in p.MAIN:
        info = entry["variants"][m]
        pre = add(engine, reader.base, pairs[m + "/B/"])
        after = add(engine, pre, pairs[m + "/C/"])
        points[m + "_B"] = observe(pre, info["pre"])
        points[m + "_BC"] = observe(after, info["state"])
    return dict(arm=arm, prompts=encoded, target=token, the=the, points=points)


def main():
    args = worker_args(argparse.ArgumentParser(description=__doc__))
    check(not prior.git("status", "--porcelain"), "commit the diagnostic first")
    manifest = read(p.MANIFEST)
    cases = p.verify(manifest)
    bank = read(p.OUT / "prompts.json")
    pins = sources()
    with prior.worker(args, cache.FOLDER, cases) as (engine, tok):
        check(engine.runtime() == manifest["runtime"], "runtime drift")
        for case in cases.values():
            encode(tok, case, bank)
        reader = engine.Reader(args, tok)
        clean = engine.sha(reader.base)
        save(OUT / "started.json", dict(utc=prior.utc(), commit=prior.git("rev-parse", "HEAD"),
                                       sources=pins, runtime=engine.runtime(), clean=clean))
        with RAW.open("x") as stream, engine.torch.no_grad():
            for arm, lock in zip(p.arms(cases), read_lines(p.LOCK), strict=True):
                check(lock["arm"] == list(arm), "wrong order")
                engine.record(stream, probe(engine, reader, arm, cases[arm[0]], bank, lock, clean))
                print(label(arm), flush=True)
    save(OUT / "finished.json", dict(utc=prior.utc(), sha256=digest(RAW)))


if __name__ == "__main__":
    main()
