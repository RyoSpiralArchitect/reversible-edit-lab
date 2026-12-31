"""Evaluate already fixed B and BC weights with the #18 panel and validators."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_bc
from analyze_knowledge import answer
from reuse_tools import bc, check, old
from reversal_design import prefixes


class Panel:
    def __init__(self, engine, reader, case, bank):
        self.engine = engine
        self.reader = reader
        tok = reader.tok
        prompts, self.targets = bc.compiled(case, bank)
        self.encoded = {k: tok.encode(q, add_special_tokens=False) for k, q in prompts.items()}
        direct = {k: tok.encode(self.targets[k], add_special_tokens=False) for k in "BC"}
        check(all(len(t) == 1 for t in direct.values()), "single-token edit targets")
        self.tokens = {k: t[0] for k, t in direct.items()}
        self.answers = bc.answers(bank)
        self.first = {k: sorted({tok.encode(" " + t, add_special_tokens=False)[0] for t in words})
                      for k, words in self.answers.items()}

    def observe(self, weights, clean=None, pre=None):
        engine, reader = self.engine, self.reader
        old.load_state(reader, weights)
        z, lp = engine.generate(reader.gpu, reader.tok, self.encoded, self.targets)
        z["prefix"] = prefixes(z["text"], self.targets)
        z["controls"] = {k: reader.tok.decode(z["ids"][k]) for k in bc.CONTROL}
        z["first"] = old.first_step(lp, self.encoded, self.tokens)
        z["logmass"] = {k: lp[i, self.first[k]].logsumexp(0).item()
                        for i, k in enumerate(self.encoded) if k in self.first}
        z["state"] = engine.sha(weights)
        for key, dist in (("clean_kl", clean), ("kl", pre)):
            if dist is not None:
                z[key] = dict(zip(self.encoded, (dist.exp() * (dist - lp)).sum(-1).tolist(), strict=True))
        return z, lp


def counts(clean, before, final, targets, answers):
    result = analyze_bc.score_arm(clean, before, final, targets)
    for group in bc.GROUPS:
        keys = [k for k in answers if k.removeprefix("extra_").startswith("far") == (group == "far")]
        hits = [[answer(z["controls"][k], answers[k]) for z in (clean, before, final)] for k in keys]
        result[group + "_eligible"] = sum(h[0] for h in hits)
        result[group + "_kept"] = sum(all(h) for h in hits)
        result[group + "_delta"] = sum(clean["ids"][k] != final["ids"][k] for k in keys)
    return result
