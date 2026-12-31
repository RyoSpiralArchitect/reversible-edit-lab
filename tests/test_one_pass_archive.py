"""Independent checksum, schedule, baseline, trigger and threshold cross-checks."""
from copy import deepcopy
import csv
import hashlib
from pathlib import Path
from statistics import median
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_one_pass_factors as factors
import one_pass_plan as p
import report_reuse_development
import score_one_pass as score
import tabulate_one_pass
from reuse_tools import digest, read, read_lines


class OnePassReceipts(unittest.TestCase):
    def test_metadata_adapter_only_excludes_two_text_columns(self):
        legacy = score.analysis
        original = legacy.META
        fields = [dict(key="q", **legacy.fixed_counts(1, i, j)) for i in (0, 1) for j in (0, 1)]
        labels = [dict(panel="novel", method="replay", **r) for r in fields]
        with self.assertRaises(TypeError):
            legacy.facts_summary(labels)
        expected = legacy.facts_summary(fields)
        with tabulate_one_pass.metadata():
            self.assertEqual(legacy.META - original, {"panel", "method"})
            self.assertEqual(legacy.facts_summary(labels), expected)
        self.assertIs(original, legacy.META)

    def test_interruption_preserves_all_original_bytes(self):
        meta = read(p.OUT / "cache.interrupted.json")
        end = read(p.OUT / "cache.finished.json")
        lines = p.CACHE.read_bytes().splitlines(keepends=True)
        self.assertEqual(len(lines), 48)
        self.assertEqual(meta["completed"], 14)
        self.assertEqual(meta["fits"], 0)
        self.assertEqual(meta["next_arm"], read_lines(p.CACHE)[14]["arm"])
        for chunk, checksum in ((lines[:14], meta["prefix_sha256"]), (lines[14:], end["suffix_sha256"])):
            self.assertEqual(hashlib.sha256(b"".join(chunk)).hexdigest(), checksum)
        self.assertEqual(digest(p.ROOT / "scripts/resume_one_pass_cache.py"), meta["recovery_sha256"])

    def test_blind_reproduction(self):
        reps = read_lines(p.OUT / "isolated.jsonl")
        self.assertEqual(len(reps), 48)
        for rep, lock in zip(reps, read_lines(p.LOCK), strict=True):
            self.assertEqual(rep["arm"], lock["arm"])
            self.assertEqual({k: v for k, v in rep.items() if k not in ("arm", "batch")},
                             lock["variants"]["replay"])
            self.assertGreater(rep["batch"][0], 2)

    def test_development_selection(self):
        rows = report_reuse_development.table()
        self.assertEqual([r["rule"] for r in rows if r["passed"] == r["chain_passed"] == 24], ["single"])

    def test_reject_wrong_pass_count_and_old_weight(self):
        hist, lock = read_lines(p.CACHE)[0], read_lines(p.LOCK)[0]
        prior, ref = [{tuple(r["arm"]): r for r in read_lines(path)}
                      for path in (p.old.PREVIOUS / "rollback.jsonl", p.bc.LOCK)]
        arm = tuple(hist["arm"])
        score.validate_history(arm, hist, lock, prior, ref)
        for k in ("calls", "reference"):
            altered = deepcopy(lock)
            if k == "calls":
                altered["variants"]["replay"]["calls"]["forward"] += 1
            else:
                altered["variants"]["guard"]["state"] = "0" * 64
            with self.assertRaises(ValueError):
                score.validate_history(arm, hist, altered, prior, ref)

    def test_recompute_from_arms(self):
        summary, data = tabulate_one_pass.analyze()
        self.assertEqual(summary, read(p.OUT / "analysis/summary.json"))
        self.assertEqual([len(data[k]) for k in ("arms", "edits", "facts")], [240, 2160, 11520])
        for group in ("novel", "wording"):
            totals = summary[group]["all"]["totals"]
            for method, result in totals.items():
                rows = [r for r in data["arms"] if (r["panel"], r["method"]) == (group, method)]
                self.assertEqual(len(rows), 24)
                for prefix in ("", "chain_"):
                    for r in rows:
                        ok = (r["B_direct"] and r["C_direct"] and not r["A_present"]
                              and r["B_para"] >= 1 and r["C_para"] >= 1
                              and r[prefix + "geo_changed"] + r[prefix + "lang_changed"] <= 10
                              and r[prefix + "far_changed"] <= 4 and r[prefix + "far_kl"] <= .02
                              and r[prefix + "geo_kl"] <= 2 and r[prefix + "lang_kl"] <= 2)
                        self.assertEqual(r[prefix + "passed"], int(ok))
                for g in ("near", "far"):
                    facts = [r for r in data["facts"] if (r["panel"], r["method"], r["group"]) == (group, method, g)]
                    self.assertEqual(len(facts), 24 * 24)
                    self.assertEqual(result[g]["clean"], result[g]["questions"] * 24)
                    self.assertEqual(result[g]["continuous"],
                                     sum(r["clean"] and r["before"] and r["final"] for r in facts))

    def test_from_raw_sequences_without_registered_scorer(self):
        def hit(text, target):
            return text.startswith(target) and (len(text) == len(target) or text[len(target)].isspace()
                                                or text[len(target)] in ".,!?;:\"')]")

        def index(filename, by_question=False):
            with (p.OUT / "analysis" / filename).open() as stream:
                return {tuple(row[k] for k in ("case", "editor", "method")) +
                        ((row["key"],) if by_question else ()): row for row in csv.DictReader(stream)}

        arms, facts = index("arms.csv"), index("facts.csv", True)
        bank = read(p.OUT / "prompts.json")
        gold = {**bank["primary"]["answers"], **{"extra_" + k: v for k, v in bank["extra_answers"].items()}}
        cases = read(p.MANIFEST)["cases"]
        for entry in read_lines(p.RAW):
            name, editor = entry["arm"]
            target = {k: cases[name][k]["target_new"]["str"] for k in "ABC"}
            base = entry["clean"]
            for method, post in entry["points"].items():
                pre = entry["pre"][method]
                key = (name, editor, method)
                row = arms.pop(key)
                b = hit(post["text"]["B"], target["B"])
                c = hit(post["text"]["C"], target["C"])
                old = hit(post["text"]["A"], target["A"])
                values = dict(B_direct=b, C_direct=c, joint=b and c, A_present=old,
                              B_before=hit(pre["text"]["B"], target["B"]),
                              B_to_C=hit(post["text"]["B"], target["C"]))
                for letter in "BC":
                    values[letter + "_para"] = sum(hit(post["text"][letter + "_para" + str(i)], target[letter])
                                                   for i in range(3))
                for field, value in values.items():
                    self.assertEqual(int(row[field]), value)
                for prefix, ref, kl in (("", pre, "kl"), ("chain_", base, "clean_kl")):
                    for group, n in (("geo", 6), ("lang", 6), ("far", 12)):
                        keys = [group + str(i) for i in range(n)]
                        changed = sum(post["ids"][q] != ref["ids"][q] for q in keys)
                        self.assertEqual(changed, int(row[prefix + group + "_changed"]))
                        self.assertEqual(median(post[kl][q] for q in keys), float(row[prefix + group + "_kl"]))
                for q, choices in gold.items():
                    fact = facts.pop((*key, q))
                    flags = [any(hit(z["controls"][q], " " + w) for w in choices) for z in (base, pre, post)]
                    self.assertEqual(flags, [int(fact[k]) for k in ("clean", "before", "final")])
                    self.assertEqual(all(flags), int(fact["continuous"]))
                    self.assertEqual(base["ids"][q] != post["ids"][q], int(fact["chain_changed"]))
        self.assertFalse(arms)
        self.assertFalse(facts)


class PostReadoutDiagnostics(unittest.TestCase):
    def test_comparisons_keep_direction_and_scale(self):
        x = np.array([[3.0], [4.0]])
        self.assertEqual(factors.diagnostics(x, -2 * x), dict(equal=0, cosine=-1., norm_ratio=.5))
        self.assertEqual(factors.diagnostics(x, x.copy()), dict(equal=1, cosine=1., norm_ratio=1.))
        for bad in (x.T, 0 * x, x * np.inf):
            with self.assertRaises(ValueError):
                factors.diagnostics(x, bad)

    def test_fit_log_validates_every_target(self):
        line = "loss 0.06 = 0.02 + 0.04 avg prob of [ Example] 0.98"
        self.assertEqual(factors.fit_summary("unrelated\n" + line, " Example"),
                         dict(logged_steps=1, last_loss=.06, last_avg_prob=.98))
        for bad in ("", line.replace("Example", "Another") + "\n" + line,
                    line.replace("0.98", "1.01"), line.replace("0.06", "nan"), (line + "\n") * 21):
            with self.assertRaises(ValueError):
                factors.fit_summary(bad, " Example")

    def test_archived_factor_coverage(self):
        cases = read(p.MANIFEST)["cases"]
        with (p.OUT / "analysis/factors.csv").open() as stream:
            layers = list(csv.DictReader(stream))
        keys = {(r["case"], r["editor"], r["layer"], r["role"], r["factor"], r["comparison"]) for r in layers}
        self.assertEqual(len(keys), len(layers))
        self.assertEqual(keys, {(name, editor, layer, role, column, pair)
                                for name, editor in p.arms(cases)
                                for layer in ("5" if editor == "rome" else "456")
                                for role in "BC" for column in "uv"
                                for pair in ("native_stale_vs_fresh", "replay_vs_without_a",
                                             "replay_vs_fresh", "without_a_vs_fresh")})
        for r in layers:
            self.assertLessEqual(abs(float(r["cosine"])), 1)
            self.assertGreater(float(r["norm_ratio"]), 0)
            if r["comparison"] == "replay_vs_without_a" and r["factor"] == "v":
                self.assertEqual(int(r["equal"]), int(r["role"] == "C"))
        with (p.OUT / "analysis/native_c.csv").open() as stream:
            traces = list(csv.DictReader(stream))
        self.assertEqual(len(traces), 48)
        self.assertEqual({(r["case"], r["editor"], r["route"]) for r in traces},
                         {(n, e, path) for n, e in p.arms(cases) if p.panel(n) == "novel"
                          for path in ("stale", "fresh")})
        for r in traces:
            self.assertTrue(1 <= int(r["logged_steps"]) <= 20)
            self.assertTrue(0 <= float(r["last_avg_prob"]) <= 1)
            self.assertRegex(r["log_sha256"], r"^[a-f0-9]{64}$")
