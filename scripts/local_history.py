"""Fixed, non-optimizing interventions at the B subject in the #19 writer."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import one_pass_plan as p
import reuse_context as ctx
from reuse_tools import check, digest, old, read, subject_prompt
from reuse_write import response
from run_one_pass import active, replay

OUT = p.ROOT / "results/20270101_local_history"
LOCAL = p.ROOT / "work" / OUT.name
REG = OUT / "precision-registration.json"
STAGES = ("prepare", "compact", "write", "evaluate")
PRIMARY = ("boost", "donor", "matched")
METHODS = ("without_a", "boost", "radius", "parallel", "donor", "matched", "mirror", "replay")
ALL = (*METHODS, "memo")
SHAPE = (192, 15)


def donors(cases):
    def group(name):
        return p.panel(name), cases[name]["pair"], cases[name]["relation"]

    mapping = {}
    for name in cases:
        mates = [s for s in cases if s != name and group(s) == group(name)]
        check(len(mates) == 1 and mates[0][:-1] == name[:-1] and {mates[0][-1], name[-1]} == {"1", "2"},
              "missing matched sibling")
        mapping[name] = mates[0]
    return mapping


def layers(editor):
    return [f"transformer.h.{i}.mlp.c_proj.weight" for i in {"rome": [5], "memit": [4, 5, 6]}[editor]]


def original_dtype(editor):
    return {"rome": np.float32, "memit": np.float64}[editor]


def payload(editor):
    n = len(layers(editor))
    count = (3072 + 768) * np.dtype(original_dtype(editor)).itemsize * n
    return dict(A=count, memo=3072*n, BC=2*count)


def sources():
    files = [OUT / "DESIGN.md", OUT / "PRECISION.md", OUT / "registration.json",
             OUT / "initial" / "prepare.jsonl", OUT / "initial" / "prepare.started.json",
             OUT / "initial" / "interruption.json", p.MANIFEST, p.CACHE, p.LOCK, p.RAW, p.OUT / "SHA256SUMS",
             p.OUT / "prompts.json", p.OUT / "sealed.json"]
    files.extend(p.ROOT / "scripts" / (f + ".py") for f in (
        "local_history", "run_local_history", "score_local_history", "run_holdout", "run_reversal",
        "reversal_design", "holdout_plan", "bc_plan", "run_bc", "run_guard_b", "run_knowledge",
        "knowledge_guard", "tabulate_one_pass"))
    return {str(f.relative_to(p.ROOT)): digest(f) for f in files}


def protocol(cases):
    return dict(sources=sources(), order=[list(a) for a in p.arms(cases)], donors=donors(cases),
                methods=list(ALL), primary=list(PRIMARY), shape=list(SHAPE), stages=list(STAGES),
                original_runtime=read(p.MANIFEST)["runtime"], scope="exposed diagnostic")


def norm(v):
    value = float(np.linalg.norm(v))
    check(value > 1e-12 and np.isfinite(value), "degenerate direction")
    return value


def intervene(method, a, b, d):
    """Match the requested local geometry at the current, path-specific x."""
    check(method in METHODS and a.ndim == 1 and a.shape == b.shape == d.shape, "bad intervention")
    a, b, d = (v.astype(float) for v in (a, b, d))
    na, nb, nd = norm(a), norm(b), norm(d)
    e = b / nb
    p_a = (a @ e) * e
    q = a - p_a
    d_perp = d - (d @ e) * e
    radius = norm(a + b)
    values = {"without_a": b, "boost": b + na * e, "radius": radius * e, "parallel": b + p_a,
              "donor": b + na * (d / nd), "matched": b + p_a + norm(q) * (d_perp / norm(d_perp)),
              "mirror": b + p_a - q, "replay": a + b}
    out = values[method]
    change = out - b
    stats = dict(a=na, b=nb, donor=nd, projection=float(a @ e), radius=radius,
                 change=float(np.linalg.norm(change)), along=float(change @ e), result=norm(out),
                 error=float(np.linalg.norm(change - a)), donor_cos=float((a / na) @ (d / nd)))
    validate_geometry(method, stats)
    return out, stats


def validate_geometry(method, s):
    from math import isclose, isfinite, sqrt
    check(method in METHODS and all(isfinite(x) for x in s.values()), "invalid layer values")
    a, b, r, h = s["a"], s["b"], s["radius"], s["projection"]
    check(min(a, b, r, s["donor"], s["result"]) > 1e-12 and abs(h) <= a and
          abs(s["donor_cos"]) <= 1 + 1e-10 and s["change"] >= 0 and s["error"] >= 0, "direction range")
    near = lambda x, y: isclose(x, y, rel_tol=1e-8, abs_tol=1e-9)
    check(near(r*r, a*a + b*b + 2*b*h) and
          near(s["result"]**2, b*b + s["change"]**2 + 2*b*s["along"]), "radius identity")
    q = sqrt(max(a*a - h*h, 0.))
    expected = {"without_a": (0., 0., a), "boost": (a, a, sqrt(max(2*a*(a-h), 0.))),
                "radius": (abs(r-b), r-b, None), "parallel": (abs(h), h, q),
                "donor": (a, None, sqrt(max(2*a*a*(1-s["donor_cos"]), 0.))),
                "matched": (a, h, None), "mirror": (a, h, 2*q), "replay": (a, h, 0.)}
    check(all(value is None or near(s[key], value) for key, value in
              zip(("change", "along", "error"), expected[method], strict=True)), "geometry mismatch")


def compile_b(engine, reader, template, subject, a, b):
    """One extra B-only preparation batch. No C factors, request or target."""
    ids, index = subject_prompt(reader.tok, template, subject)
    rows, width = SHAPE
    check(len(ids) <= width and list(a) == list(b) and b, "unexpected B layout")
    torch = engine.torch
    check(not torch.is_grad_enabled(), "no gradients in preparation")
    old.load_state(reader, reader.base)
    batch = torch.full((rows, width), reader.tok.eos_token_id, device="mps", dtype=torch.long)
    batch[0, :len(ids)] = torch.tensor(ids, device="mps")
    memo, hooks = {}, []

    def hook(n):
        def capture(_, args, out):
            check(n not in memo and out.dtype == torch.float32, "unexpected preparation layer")
            x = args[0][0, index].detach().cpu().double().numpy()
            v = (response(a[n], x) + response(b[n], x)).astype(np.float32)
            check(v.shape == (768,) and np.isfinite(v).all(), "invalid cached vector")
            memo[n] = v
            out = out.clone()
            out[0, index] += torch.as_tensor(v, device=out.device)
            return out
        return capture

    try:
        for n in b:
            module = reader.gpu.get_submodule(n.removesuffix(".weight"))
            hooks.append(module.register_forward_hook(hook(n)))
        reader.gpu.transformer(input_ids=batch, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    check(list(memo) == list(b) and active(engine, reader) == engine.sha(reader.base), "preparation drift")
    return memo


def write_one(engine, reader, request, method, b, c, *, a=None, other=None, memo=None):
    """Only substitute the response callback. Routing and calls stay in #19."""
    check(method in ALL and list(b) == list(c), "method or layers")
    if method == "memo":
        check(a is other is None and memo and list(memo) == list(b), "memo must not consume A")
        check(all(v.shape == (768,) and v.dtype == np.float32 and np.isfinite(v).all()
                  for v in memo.values()), "memo format")
    else:
        check(memo is None and a and other and list(a) == list(other) == list(b), "missing history")
    names = iter(b)
    rows = {}

    def targets(pa, pb, pc, x, y):
        n = next(names)
        check(pb is b[n] and pc is c[n], "layer order")
        if method == "memo":
            value, stats = memo[n], {}
        else:
            check(pa is a[n], "mispaired history")
            value, stats = intervene(method, response(pa, x), response(pb, x), response(other[n], x))
        rows[n] = stats
        return value, response(pb, y) + response(pc, y)

    with patch.object(ctx, "targets", targets):
        first, last, info = replay(engine, reader, request, b, c, a)
    check(list(rows) == list(b), "incomplete capture")
    return first, last, dict(info, geometry=rows)
