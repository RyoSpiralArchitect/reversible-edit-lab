"""Model-free test doubles for stimulus compilation, selection and independent scoring."""
from collections import Counter
from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import holdout_plan as plan
import holdout_ledger as ledger
import run_holdout as runner
import score_holdout as scorer
from edit_c_observations import PROBES, prefixes
from reversal_design import label, save

NATIVE = (1.0, 0.0)
SECOND = (0.75, 0.0)


class Tokenizer:
    def __init__(self):
        self.items = []

    def encode(self, word, add_special_tokens):
        if word not in self.items:
            self.items.append(word)
        return [self.items.index(word)]

    def decode(self, tokens):
        return self.items[tokens[0]]


def toy_bank():
    return {k: (f"Toy probe {k} for {{}}" if k.startswith("a_") else
                [f"Test {k} item {i}" + (" of {}" if k not in plan.PANELS else "")
                 for i in range(len(values))]) for k, values in plan.DEV.items()}


def output(targets, joint=True, fail_c=False):
    text = {k: " unknown" if k == "A" else t + "." for k, t in targets.items()}
    if not joint:
        text["B"] = targets["B"] + "suffix"
    if fail_c:
        for i in range(3):
            text["C_para" + str(i)] = " absent"
    return dict(ids={k: [42] * 6 for k in PROBES}, text=text, prefix=prefixes(text, targets))


def make_grid(arm, targets):
    pre = plan.fingerprint(arm)
    points = []
    for dose in plan.GRID:
        g, h = dose
        after = output(targets, dose in (NATIVE, SECOND), dose == NATIVE)
        points.append(dict(C_gain=g, B_boost=h, state=plan.fingerprint([arm, dose]), pre=pre,
                           **after, kl=dict.fromkeys(PROBES, 0.01)))
    return dict(arm=list(arm), source="live", device="mps", before=output(targets, False),
                updates={"B": "a" * 64, "C": "b" * 64}, pre=pre, targets=targets, points=points)


class Compilation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = plan.read(plan.PLAN)
        cls.history = plan.inventory()
        cls.cases, cls.log = plan.allocate(cls.plan, cls.history)

    def test_deterministic_balanced_no_shared_families(self):
        cases, _ = plan.allocate(self.plan, self.history)
        self.assertEqual(self.cases, cases)
        rows = [c for c in cases.values() if c["panel"] == "new"]
        counts = Counter((c["pair"], c["relation"]) for c in rows)
        self.assertEqual(len(counts), 6)
        self.assertEqual(set(counts.values()), {2})
        subjects, targets = set(), set()
        for c in rows:
            self.assertEqual(c["A"]["subject"] == c["B"]["subject"], c["pair"] == "conflicting_targets")
            self.assertEqual(c["C"]["prompt"] == plan.LANG, c["relation"] == "different_relation")
            self.assertEqual(c["A"]["prompt"] == plan.NATIVE, c["pair"] == "different_relations")
            subjects.update(c[k]["subject"] for k in "ABC")
            targets.update(c[k]["target_new"]["str"] for k in "ABC")
        self.assertEqual((len(subjects), len(targets)), (32, 36))
        self.assertTrue(all(t.startswith(" ") and t[1:] == t.strip() for t in targets))

    def test_canonical_aliases_and_exhaustion(self):
        rejected = {x["candidate"]: x["family"] for x in self.log["rejected"]}
        self.assertEqual(rejected["España"], "spain")
        self.assertEqual(rejected["C. Dickens"], "charles dickens")
        self.assertEqual(rejected["Korean"], "korean")
        self.assertEqual(plan.family("Ｃ．  DICKENS"), plan.family("C. Dickens"))
        with self.assertRaisesRegex(ValueError, "ambiguous alias"):
            plan.compile_aliases({"a": ["b"], "B": ["c"]})
        with self.assertRaisesRegex(ValueError, "insufficient"):
            plan.allocate(dict(self.plan, languages=["German"]), self.history)

    def test_digest_binds_order_wording_and_ids_without_disclosing_bank(self):
        bank = toy_bank()
        m, envelope = plan.compile_plan(self.plan, bank, Tokenizer())
        self.assertEqual(m["sealed"], plan.fingerprint(envelope))
        self.assertNotIn(bank["capital"][0], json.dumps(m))
        self.assertEqual(m["panels"], {"new": 96, "wording": 48})
        for key in ("capital", "far"):
            changed = deepcopy(bank)
            changed[key].reverse()
            self.assertNotEqual(m["sealed"], plan.compile_plan(self.plan, changed, Tokenizer())[0]["sealed"])
        with patch.object(Tokenizer, "encode", return_value=[2, 3]), self.assertRaisesRegex(ValueError, "token"):
            plan.compile_plan(self.plan, bank, Tokenizer())

    def test_retire_used_control_shapes_prior_banks_contexts_and_leaks(self):
        alias = plan.compile_aliases(self.plan["aliases"])
        for key, text in [("capital", plan.DEV["capital"][0]),
                          ("capital", "In a report, The capital of {} is"),
                          ("capital", plan.read(plan.PAST / "matched.json")["capital"][0]),
                          ("language", plan.read(plan.PAST / "policy.json")["language"][2]),
                          ("far", "Ｔhe opposite of HOT?! is"),
                          ("far", "In a new form, Roma is"),
                          ("far", "A test about Dickens"),
                          ("geo", "The capital of New Zealand is")]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                b = toy_bank()
                b[key][0] = text
                plan.seal(self.cases, b, alias, self.history)

    def test_bad_cardinality_run_ids_and_bank_duplicates(self):
        with self.assertRaises(ValueError):
            plan.locations({"run": "../other"})
        with self.assertRaises(ValueError):
            plan.earlier_runs({"run": "one", "exclude_runs": ["one"]})
        b = toy_bank()
        b["geo"][0] = b["geo"][1].upper()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            plan.bank_ids(b, {})
        b["geo"].pop()
        with self.assertRaisesRegex(ValueError, "probe count"):
            plan.bank_ids(b, {})


class LockedScoring(unittest.TestCase):
    def setUp(self):
        self.case = dict(panel="new", **{k: dict(prompt=plan.CAP, subject=k, target_new={"str": " city" + k})
                                        for k in "ABC"})
        self.cases = {"one": self.case}
        self.arm = ("one", "rome", "stale")
        self.bank = toy_bank()
        self.targets = plan.probes(self.case, self.bank)[1]
        self.row = make_grid(self.arm, self.targets)
        self.entry = ledger.decision_entry(self.row, self.targets)
        self.test = deepcopy(self.row)
        self.test["points"] = [p for p in self.test["points"] if ledger.gain(p) in (NATIVE, SECOND)]
        self.lock = {"arms": {}, "decisions": []}
        for a in plan.arms(self.cases):
            e = self.entry if a == self.arm else {"choices": dict.fromkeys(plan.SELECTORS)}
            self.lock["arms"][label(a)] = e
            for s in plan.SELECTORS:
                self.lock["decisions"].append(dict(arm=a, selector=s, choice=e["choices"][s]))

    def evaluate(self, records, partial=False):
        return scorer.evaluate_records(self.cases, self.lock, self.bank, records, partial)

    def test_baseline_reads_direct_only_and_eligibility_is_exhaustive(self):
        self.assertEqual(self.entry["choices"]["baseline"]["dose"], NATIVE)
        self.assertEqual(self.entry["choices"]["constrained"]["dose"], SECOND)
        self.assertEqual(len(self.entry["eligibility"]), 36)
        native = next(p for p in self.entry["eligibility"] if p["dose"] == NATIVE)
        self.assertEqual(native["baseline"], [])
        self.assertEqual(native["constrained"], ["C_para"])
        self.assertEqual(ledger.selected(self.entry), [SECOND, NATIVE])

    def test_no_rescue_when_sealed_order_reverses(self):
        saved = deepcopy(self.lock)
        for p in self.test["points"]:
            p.update(output(self.targets, fail_c=ledger.gain(p) == SECOND))
        results = self.evaluate([self.test])
        self.assertEqual(self.lock, saved)
        self.assertEqual(scorer.tally([results[(*self.arm, "baseline")]])["passed"], 1)
        self.assertEqual(scorer.tally([results[(*self.arm, "constrained")]])["passed"], 0)

    def test_duplicate_choice_or_same_state_evaluated_once(self):
        self.entry["choices"]["constrained"]["state"] = self.entry["choices"]["baseline"]["state"]
        self.assertEqual(ledger.selected(self.entry), [NATIVE])
        self.test["points"] = [self.test["points"][1]]
        results = self.evaluate([self.test])
        self.assertIs(results[(*self.arm, "baseline")][1], results[(*self.arm, "constrained")][1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.evaluate([self.test, self.test])

    def test_unscored_points_invalid_kl_and_tampered_states_abort(self):
        for edit in (lambda p: p.update(C_gain=.70),
                     lambda p: p.update(state="1" * 64),
                     lambda p: p.update(pre="2" * 64),
                     lambda p: p["kl"].update(far0=float("inf")),
                     lambda p: p["kl"].pop("lang2"),
                     lambda p: p["ids"].update(geo1=[50256, 42]),
                     lambda p: p["prefix"].update(B=False)):
            record = deepcopy(self.test)
            edit(record["points"][0])
            with self.assertRaises(ValueError):
                self.evaluate([record])
        with self.assertRaisesRegex(ValueError, "unscheduled"):
            self.evaluate([self.row])
        self.row["points"].pop()
        with self.assertRaisesRegex(ValueError, "grid"):
            ledger.decision_entry(self.row, self.targets)

    def test_partial_technical_loss_and_abstention_are_distinct(self):
        with self.assertRaises(ValueError):
            self.evaluate([])
        results = self.evaluate([], True)
        group = [results[(*self.arm, "baseline")], results["one", "rome", "fresh", "baseline"]]
        stats = scorer.tally(group)
        self.assertEqual((stats["technically_missing"], stats["abstained"]), (1, 1))
        self.assertEqual((stats["known_lower"], stats["possible_upper"]), (0, .5))
        self.assertEqual(scorer.contrast([group, group], plan.PATHS), {"withheld": "technical_missing"})

    def test_ledger_hash_rechecked_before_bank_access(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            save(out / "ledger.json", self.lock)
            save(out / "lock.json", {"ledger": plan.fingerprint(self.lock)})
            with patch.object(ledger, "build", return_value=self.lock):
                ledger.verify_lock(out, {})
                damaged = deepcopy(self.lock)
                damaged["decisions"][0]["choice"]["dose"] = [.7, 0]
                (out / "ledger.json").write_text(json.dumps(damaged))
                with self.assertRaisesRegex(ValueError, "ledger drift"):
                    ledger.verify_lock(out, {})

    def test_bad_preimage_fails_before_seal_is_opened(self):
        # A fake worker with the wrong pre-C hash must never see a prompt or generate.
        from unittest.mock import Mock
        engine, vault = Mock(), Mock()
        engine.rebuild.return_value = ({"updates": self.row["updates"]}, {}, Mock())
        engine.sha.return_value = "0" * 64
        with patch.object(runner, "locked", return_value=self.lock), \
                patch.object(runner, "digest") as bank_read, self.assertRaisesRegex(ValueError, "input drift"):
            runner.evaluate(None, engine, None, None, None, {"cases": self.cases}, "commit", vault)
        bank_read.assert_not_called()
        engine.Reader.return_value.measure.assert_not_called()

    def test_bad_selected_state_fails_before_opening_the_bank(self):
        from unittest.mock import Mock
        engine = Mock()
        engine.rebuild.return_value = ({"updates": self.row["updates"]}, {}, Mock())
        engine.sha.side_effect = [self.row["pre"], "0" * 64]
        with patch.object(runner, "locked", return_value=self.lock), \
                patch.object(runner, "digest") as bank_read, self.assertRaisesRegex(ValueError, "selected state"):
            runner.evaluate(None, engine, None, None, None, {"cases": self.cases}, "commit", None)
        bank_read.assert_not_called()
        engine.Reader.return_value.measure.assert_not_called()

    def test_admitting_an_uncommitted_lock_stops_before_model_or_prompts(self):
        from unittest.mock import Mock
        engine = Mock()
        with patch.object(runner, "original", return_value="registration"), \
                patch.object(runner, "digest") as bank_read, self.assertRaisesRegex(ValueError, "separate ledger"):
            runner.evaluate(None, engine, None, Path("."), None, {}, "registration", None)
        bank_read.assert_not_called()
        engine.Reader.assert_not_called()

    def test_registration_not_overwritten_and_recommit_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            filename = Path(folder) / "attempt.json"
            save(filename, {"status": "in_progress"})
            with self.assertRaises(FileExistsError):
                save(filename, {})
        with patch.object(runner, "git", side_effect=["first", "blob-A", "blob-B"]):
            with self.assertRaisesRegex(ValueError, "modified after"):
                runner.original(plan.PLAN)


class PreviousRunRegression(unittest.TestCase):
    def test_previous_policy_table_rebuilt_verbatim(self):
        old = plan.PAST
        manifest = plan.read(old / "manifest.json")
        frozen = ledger.build(old, manifest)
        self.assertEqual(Counter(d["panel"] for d in frozen["decisions"]), plan.PANELS_SIZE)
        data = scorer.evaluate_records(manifest["cases"], frozen, plan.read(old / "policy.json"),
                                       plan.read_lines(old / "policy.jsonl"))
        result = scorer.summarize(manifest["cases"], data)
        expected = plan.read(old / "analysis/summary.json")
        for panel, editors in result.items():
            for editor, stats in editors.items():
                target = expected[panel]["policy"][editor]
                for kind in ("paths", "selectors"):
                    self.assertEqual(json.loads(json.dumps(stats[kind])), target[kind])
                for path, groups in stats["counts"].items():
                    for selector, counts in groups.items():
                        original = target["counts"][path][selector]
                        self.assertEqual(counts["passed"], original["pass"])
                        self.assertEqual(counts["abstained"], original["abstained"])
                        self.assertEqual(counts["failures"], original["failures"])
        output = io.StringIO()
        scorer.write_csv(output, frozen, data)
        self.assertEqual(len(output.getvalue().splitlines()), 145)


if __name__ == "__main__":
    unittest.main()
