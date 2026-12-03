"""Offline audit of the GPT-2 XL wording contrast and its held-out transfer test."""
import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from report_live_precision import bit_equal, cast, compare, panel_spec, phrase, read, require, sha, snapshot
from reversible_edit.roundoff import RoundoffPatch, apply_roundoff_patch, storage_bit_digest

# Independent scoring specification mirroring experiments/xl_paraphrase_plan.md.
FORMS = dict(canonical="The access phrase for {} is", noun="The password for {} is",
             frame="The access phrase assigned to {} is", joint="The password assigned to {} is",
             far1="The passphrase of {} is", far2="For {}, the access code is")
CORE = ("canonical", "noun", "frame", "joint")
FAR = ("far1", "far2")
ARMS = ("canonical", "crossed")
DTYPES = ("bfloat16", "float32")
LAYER = "transformer.h.17.mlp.c_proj.weight"


def require_sha(value):
    require(len(value) == 64 and all(c in "0123456789abcdef" for c in value), "invalid SHA256")


def eq_assess(a, b):
    old = compare(a["original"], b["original"])
    forms = a["forms"], b["forms"]
    return {"state": old["state"], "original_logits": old["logits"], "original_tokens": old["generations"],
            "forms_logits": forms[0]["logits"] == forms[1]["logits"],
            "forms_tokens": [(p["id"], p["generated_ids"]) for p in forms[0]["probes"]] ==
                            [(p["id"], p["generated_ids"]) for p in forms[1]["probes"]]}


def form_scores_equal(a, b):
    """Compare the numerical wording measurements recorded alongside native logits."""
    def scores(snapshot):
        return [(p["id"], p["first"], p["forced"], p["target_logp"]) for p in snapshot["forms"]["probes"]]
    return scores(a) == scores(b)


def score_tokens(row, tok, target):
    ids = row["generated_ids"]
    eos = tok.token_to_id("<|endoftext|>")
    require(1 <= len(ids) <= 8 and eos not in ids[:-1] and (len(ids) == 8 or ids[-1] == eos),
            "generation length: " + row["id"])
    text = tok.decode(ids, skip_special_tokens=False)
    target_ids = tok.encode(target, add_special_tokens=False).ids
    require(text == row["generated"] and target_ids == row["target_ids"] and row["target"] == target,
            "generated or target tokens: " + row["id"])
    require(row["whole_word_match"] == phrase(ids, text, target_ids, target)
            and row["target_prefix_match"] == (ids[:len(target_ids)] == target_ids), row["id"])
    return target_ids


def check_form(row, tok, case, form, templates=FORMS):
    prompt = templates[form].format(case["subject"])
    ids = score_tokens(row, tok, case["target_new"]["str"])
    require(row["form"] == form and row["id"] == case["case_id"] + "/" + form and
            row["case_id"] == case["case_id"] and row["prompt"] == prompt, row["id"])
    enc = tok.encode(prompt, add_special_tokens=False)
    end = prompt.index(case["subject"]) + len(case["subject"])
    position, = [i for i, (a, b) in enumerate(enc.offsets) if a < end <= b]
    require(row["prompt_ids"] == enc.ids and row["subject_index"] == position and
            row["subject_token"] == tok.decode([enc.ids[position]]), "subject lookup")
    require(row["first"]["target_id"] == ids[0] and
            row["first"]["top_token_id"] == row["generated_ids"][0], "first-token score")
    require([s["target_id"] for s in row["forced"]] == ids, "forced target alignment")
    for score in [row["first"], *row["forced"]]:
        require(1 <= score["rank"] <= tok.get_vocab_size() and math.isfinite(score["logp"]) and
                math.isfinite(score["margin"]) and score["logp"] <= 0 and
                (score["rank"] == 1) == (score["margin"] >= 0), "invalid target scores")
    require(math.isclose(row["target_logp"], sum(s["logp"] for s in row["forced"]), abs_tol=1e-7),
            "sequence log probability")


def load_assess(path, tok, cases, templates=FORMS):
    data = read(path)
    require_sha(data["original"]["state"])
    require_sha(data["original"]["logits"])
    require_sha(data["forms"]["logits"])
    for (pid, kind, prompt, target), row in zip(panel_spec(cases), data["original"]["probes"], strict=True):
        require((row["id"], row["kind"], row["prompt"]) == (pid, kind, prompt), pid)
        score_tokens(row, tok, target)
    for (case, form), row in zip(((c, f) for c in cases for f in templates), data["forms"]["probes"], strict=True):
        check_form(row, tok, case, form, templates)
    return data


def verify_source(directory, workspace, precision, old, *, expected_sources=None):
    manifest = read(directory/"run.json")
    ref_dir = workspace/"calibration"
    ref = read(ref_dir/"run.json")
    for key in ("model_revision", "model_files", "contexts", "hparams", "upstream_commit", "frozen_covariances",
                "author", "torch", "transformers", "precision_policy"):
        require(manifest[key] == old[key], precision + " " + key)
    require(manifest["reference_manifest_sha256"] == sha(ref_dir/"run.json") and
            manifest["model_revision"] == ref["model_revision"] and manifest["dtype"] == "torch." + precision and
            manifest["device"] == "mps" and manifest["deterministic"] and manifest["threads"] == 1 and
            manifest["seed"] == 7 and manifest["mps_fallback"] == "0", "execution provenance")
    for name, expected in manifest["model_files"].items():
        require(sha(workspace/"gpt2-xl"/name) == expected, "model " + name)
    for name, expected in manifest["frozen_covariances"].items():
        require(sha(ref_dir/name) == expected, name)
    if expected_sources is None:
        expected_sources = {
            "experiments/xl_paraphrase_plan.md", "experiments/novel_information_panel.json",
            "scripts/run_xl_paraphrases.py", "scripts/paraphrase_assay.py", "scripts/paraphrase_editor.py",
            "scripts/live_precision_chain.py", "scripts/live_precision_editor.py", "scripts/live_precision_assay.py",
        }
    require(set(manifest["sources"]) == expected_sources, "source inventory")
    for name, expected in manifest["sources"].items():
        content = subprocess.check_output(["git", "show", f'{manifest["source_commit"]}:{name}'], cwd=ROOT)
        require(hashlib.sha256(content).hexdigest() == expected, "source " + name)
    verify_author(directory/"work", ref, manifest["author"], ROOT/"work/upstream-memit-cpu")
    return manifest["source_commit"]


def verify_author(scratch, reference, expected, upstream):
    require(expected["base_files"] == reference["upstream_files"], "upstream source pins")
    if (scratch/"author_live_precision").exists() or (scratch/"author_live_precision.diff").exists():
        require(sha(scratch/"author_live_precision.diff") == expected["adaptation_diff_sha256"],
                "source adaptation diff")
        for name, digest in expected["adapted_files"].items():
            require(sha(scratch/"author_live_precision"/name) == digest, "adapter " + name)
    else:
        from live_precision_editor import prepare_author
        with tempfile.TemporaryDirectory() as temp:
            _, regenerated = prepare_author(upstream, Path(temp), reference)
            require(regenerated == expected, "regenerated author source hashes or diff")


def locate_receipt(dest, arm, case):
    name = f"{arm}-{case}-receipt.npz"
    public = dest/"receipts"/name
    scratch = dest/"work"/name
    if public.exists() and scratch.exists():
        require(sha(public) == sha(scratch), "public and scratch records differ for " + name)
    return public if public.exists() else scratch


def record_comparison(cell, row, key, measured, finalized):
    cell[key] = measured
    if finalized or key in row:
        require(key in row and row[key] == measured, "missing or inconsistent " + key)


def verify_inputs(path, tok, case, arm):
    verify_context(read(path), tok, case, arm, [FORMS[f] for f in ("joint", "far1", "far2")])


def verify_context(data, tok, case, arm, held_out):
    forms = ("canonical", "canonical", "canonical") if arm == "canonical" else ("canonical", "noun", "frame")
    subject = case["subject"]
    target_ids = tok.encode(case["target_new"]["str"], add_special_tokens=False).ids
    require(data["arm"] == arm and data["target_ids"] == target_ids and data["subject"] == subject and
            data["maximum_optimizer_steps"] == 20 and data["kl_template"] == "{} is a" and
            data["held_out_templates"] == sorted(held_out), "optimization settings")
    for row, cache, form, prefix in zip(data["training_rows"], data["cached_contexts"], forms,
                                        ("{}", "Today, {}", "In a report, {}"), strict=True):
        relation = FORMS[form]
        template = prefix.format(relation)
        prompt = template.format(subject)
        enc = tok.encode(prompt, add_special_tokens=False)
        end = prompt.index(subject) + len(subject)
        pos, = [i for i, (a, b) in enumerate(enc.offsets) if a < end <= b]
        require(cache.format(FORMS["canonical"]) == template and
                (row["relation_template"], row["resolved_template"], row["prompt"]) == (relation, template, prompt)
                and row["key_lookup_index"] == row["value_lookup_index"] == pos and
                row["lookup_token_id"] == enc.ids[pos] and row["teacher_input_ids"] == enc.ids + target_ids[:-1]
                and row["prompt_token_ids"] == enc.ids, "unaligned training input")


def receipt(path, expected, base, precision):
    require(sha(path) == expected["sha256"] and path.stat().st_size == expected["bytes"], str(path))
    with np.load(path, allow_pickle=False) as fields:
        require(set(fields.files) == {"left", "right", "patch", "edited_digest"}, str(path))
        a, b = fields["left"], fields["right"]
        require(a.shape == (base.shape[0], 1) and b.shape == (base.shape[1], 1) and
                a.dtype == b.dtype == np.float32, "factor layout")
        update = a @ b.T
        original = cast(base, precision)
        edited = cast(original + update, precision)
        pred = cast(edited - update, precision)
        patch = RoundoffPatch.from_bytes(fields["patch"].tobytes())
        require(patch.precision == precision and patch.exact and
                patch.mismatch_count == expected["mismatches"] and
                patch.predicted_digest == expected["predicted"] and patch.target_digest == expected["target"],
                "correction metadata")
        require(not bit_equal(edited, original) and storage_bit_digest(edited, precision) ==
                str(fields["edited_digest"].item()) == expected["edited"], "independent edited bits")
        require(bit_equal(apply_roundoff_patch(pred, patch), original), "independent rollback")
        edited.flat[0] = 1.0 if edited.flat[0] != 1.0 else 0.0
        require(storage_bit_digest(edited, precision) != expected["edited"], "wrong source was accepted")
        pred.flat[0] = 1.0 if pred.flat[0] != 1.0 else 0.0
        try:
            apply_roundoff_patch(pred, patch)
        except ValueError as error:
            require("state digest" in str(error), "unexpected predictor rejection")
        else:
            raise ValueError("wrong predictor was accepted")


def odds(logp):
    # log odds of generating the entire target prefix under teacher forcing.
    return logp - math.log(-math.expm1(logp)) if logp < 0 else None


def contrast(before, edited):
    x, y = before["target_logp"], edited["target_logp"]
    a, b = odds(x), odds(y)
    return {"success": edited["whole_word_match"], "absent": not before["whole_word_match"],
            "generated": edited["generated"], "before_generated": before["generated"],
            "base_logp": x, "edited_logp": y, "delta_logp": y - x,
            "delta_log_odds": b-a if b is not None and a is not None else None,
            "base_first_rank": before["first"]["rank"], "edited_first_rank": edited["first"]["rank"],
            "delta_first_rank": edited["first"]["rank"] - before["first"]["rank"],
            "base_first_margin": before["first"]["margin"], "edited_first_margin": edited["first"]["margin"],
            "base_forced": before["forced"], "edited_forced": edited["forced"]}


def evaluate_cell(base, edited, cid, templates=FORMS):
    old, new = [{p["id"]:p for p in d["forms"]["probes"]} for d in (base, edited)]
    result, leaks = {}, {}
    for form in templates:
        key = cid + "/" + form
        result[form] = contrast(old[key], new[key])
        def sibling_hits(rows):
            target = new[key]
            return {k for k,r in rows.items() if r["form"] == form and r["case_id"] != cid and
                    phrase(r["generated_ids"], r["generated"], target["target_ids"], target["target"])}
        pre, post = sibling_hits(old), sibling_hits(new)
        leaks[form] = {"baseline": sorted(pre), "edited": sorted(post), "new": sorted(post - pre)}
    old_controls, new_controls = [{p["id"]:p for p in d["original"]["probes"] if p["kind"] == "control"}
                                  for d in (base, edited)]
    known = [k for k,p in old_controls.items() if p["whole_word_match"]]
    lost = [k for k in known if not new_controls[k]["whole_word_match"]]
    return {"forms":result, "leaks":leaks, "known":len(known), "retained":len(known)-len(lost), "lost":lost}


def hook_summary(path, tok, case):
    data = read(path)
    outcomes = data["outcomes"]
    for row in outcomes.values():
        check_form(row, tok, case, "joint")
    require(data["case_id"] == case["case_id"] and data["layer"] == 17 and data["site"] == "subject_last" and
            data["hooks_restored"] and data["sham_equal"] and outcomes["zero"] == outcomes["native"], "sham")
    gains = data["gains"]
    diff = gains["canonical"]["alpha"] - gains["joint"]["alpha"]
    require(math.isclose(data["canonical_minus_joint"], diff) and
            math.isclose(data["shift_norm"], abs(diff)*data["value_norm"]), "hook displacement")
    require_sha(data["native_logits_sha"])
    for f in CORE:
        g = gains[f]
        require(math.isclose(g["cosine"], g["alpha"]/(g["x_norm"]*data["key_norm"])) and
                math.isclose(g["ideal_write_norm"], abs(g["alpha"])*data["value_norm"]), "gain")
    return {"gains": gains, "shift_norm": data["shift_norm"], "sham_equal": True,
            "contrasts": {k:contrast(outcomes["native"], row) for k,row in outcomes.items()}}


def audit(run, workspace):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(workspace/"gpt2-xl/tokenizer.json"))
    weight = snapshot(workspace/"gpt2-xl/model.safetensors", layers=(17,))[LAYER]
    return audit_cells(run, workspace, tok, weight)


def audit_cells(run, workspace, tok, weight):
    cases = read(ROOT/"experiments/novel_information_panel.json")["cases"]
    records = []
    sources = {}
    for precision in DTYPES:
        dest = run/precision
        old = ROOT/"results/20261202_live_scale"/("rome-"+precision)
        if (dest/"run.json").exists():
            sources[precision] = verify_source(dest, workspace, precision, read(old/"run.json"))
        baseline = load_assess(dest/"baseline.json", tok, cases) if (dest/"baseline.json").exists() else None
        repeat = load_assess(dest/"no-edit.json", tok, cases) if (dest/"no-edit.json").exists() else None
        no_edit = bool(baseline and repeat and all(eq_assess(baseline, repeat).values())
                       and form_scores_equal(baseline, repeat))
        baseline_old = bool(baseline and all(compare(baseline["original"], read(old/"baseline.json")).values()))
        for arm in ARMS:
            summary = {r["case"]:r for r in read(dest/arm/"summary.json")} if (dest/arm/"summary.json").exists() else {}
            for i, case in enumerate(cases):
                cid = case["case_id"]
                next_case = cases[(i+1)%len(cases)]
                next_id = next_case["case_id"]
                d = dest/arm/cid
                cell = {"precision": precision, "arm": arm, "case": cid, "next": next_id,
                        "no_edit": no_edit, "baseline_old":baseline_old, "complete":False}
                records.append(cell)
                finalized = cid in summary
                cell["finalized"] = finalized
                cell["provisional"] = not finalized and (d/"A.json").is_file()
                row = read(d/"row.json") if (d/"row.json").is_file() else {}
                if row:
                    require(row.get("case") == cid and row["next"] == next_id and row["precision"] == precision and
                            row["arm"] == arm, "case identity " + str(d))
                if finalized:
                    require(row == summary[cid], "row summary coherence")
                if "error" in row:
                    cell["error"] = row["error"]
                if not baseline or not (d/"A.json").exists():
                    cell.setdefault("error", "missing baseline or A"); continue
                a = load_assess(d/"A.json", tok, cases)
                cell.update(evaluate_cell(baseline,a,cid))
                cell["changed"] = a["original"]["state"] != baseline["original"]["state"]
                if arm == "canonical":
                    cell["previous_A"] = compare(a["original"], read(old/cid/"A.json"))
                verify_inputs(d/"A-inputs.json", tok, case, arm)
                if "receipt" in row:
                    receipt(locate_receipt(dest, arm, cid), row["receipt"], weight, precision)
                    cell["receipt_verified"] = True
                elif not finalized:
                    path = locate_receipt(dest, arm, cid)
                    if path.is_file():
                        cell["unbound_receipt"] = {"bytes": path.stat().st_size, "sha256": sha(path)}
                if (d/"intervention.json").exists():
                    cell["hook"] = hook_summary(d/"intervention.json",tok,case)
                if (d/"undo.json").is_file():
                    restored = load_assess(d/"undo.json", tok, cases)
                    undo = eq_assess(baseline, restored)
                    cell["undo_form_scores_equal"] = form_scores_equal(baseline, restored)
                    record_comparison(cell, row, "undo", undo, finalized)
                else:
                    cell.setdefault("error","missing undo")
                next_a = dest/arm/next_id/"A.json"
                if not (d/"next-B.json").exists():
                    cell.setdefault("error","missing B"); continue
                verify_inputs(d/"next-B-inputs.json", tok, next_case, arm)
                after_b = load_assess(d/"next-B.json",tok,cases)
                if not next_a.exists():
                    cell["observed_next_state"] = after_b["original"]["state"]
                    cell["observed_next_changed"] = after_b["original"]["state"] != baseline["original"]["state"]
                    cell.setdefault("error","missing independently measured direct reference"); continue
                ref = load_assess(next_a,tok,cases)
                changed = ref["original"]["state"] != baseline["original"]["state"]
                matched = eq_assess(ref,after_b)
                cell["next_form_scores_equal"] = form_scores_equal(ref, after_b)
                record_comparison(cell, row, "next_changed", changed, finalized)
                record_comparison(cell, row, "next_match", matched, finalized)
                cell["complete"] = bool(finalized and "error" not in cell and no_edit and baseline_old and precision in sources
                    and cell.get("receipt_verified") and cell.get("hook") and row.get("rejections")==2
                    and cell["changed"] and cell["next_changed"] and all(cell["undo"].values())
                    and all(cell["next_match"].values()) and cell["undo_form_scores_equal"]
                    and cell["next_form_scores_equal"])
    return {"sources":sources, "cells":records, "arms":summaries(records)}


def summaries(records):
    arms=[]
    for precision in DTYPES:
        arms_for_dtype = {}
        for arm in ARMS:
            cells=[x for x in records if x["precision"]==precision and x["arm"]==arm]
            observed=[x for x in cells if "forms" in x]
            hits={f:sum(x["forms"][f]["success"] for x in observed) for f in FORMS}
            paired={f:{m:avg([x["forms"][f][m] for x in observed if x["forms"][f][m] is not None])
                       for m in ("delta_logp","delta_log_odds","delta_first_rank")} for f in FORMS}
            lc = {s:{f:sum(len(x["leaks"][f][s]) for x in observed) for f in FORMS}
                  for s in ("baseline","edited","new")}
            def avg_delta(positive, negative):
                return avg([x["forms"][positive]["delta_logp"]-x["forms"][negative]["delta_logp"] for x in observed])
            contrasts = {"noun_at_for": avg_delta("noun","canonical"), "noun_at_assigned": avg_delta("joint","frame"),
                         "frame_at_phrase": avg_delta("frame","canonical"),"frame_at_password":avg_delta("joint","noun"),
                         "interaction":avg([x["forms"]["joint"]["delta_logp"]-x["forms"]["frame"]["delta_logp"]
                                            -x["forms"]["noun"]["delta_logp"]+x["forms"]["canonical"]["delta_logp"]
                                            for x in observed])}
            item={"precision":precision, "arm":arm, "planned":len(cells), "scored":len(observed),
                  "complete":sum(x["complete"] for x in cells), "hits":hits, "paired":paired,
                  "factorial_delta_logp":contrasts, "leak_counts":lc, "known":sum(x["known"] for x in observed),
                  "retained":sum(x["retained"] for x in observed),
                  "initially_absent":{f:sum(x["forms"][f]["absent"] for x in observed) for f in FORMS}}
            item["gates"]={"complete":item["complete"]==3, "direct":hits["canonical"]==3,
                           "joint_absent":item["initially_absent"]["joint"]==3,
                           "joint":hits["joint"]>=2,"no_new_core_leaks":len(observed)==3 and sum(lc["new"][f] for f in CORE)==0,
                           "retention":len(observed)==3 and all(x["known"]==x["retained"]>0 for x in observed)}
            arms_for_dtype[arm]=item
            arms.append(item)
        crossed,canonical=arms_for_dtype["crossed"],arms_for_dtype["canonical"]
        crossed["gates"]["greater_than_canonical"]=(canonical["complete"]==3 and
                                                   crossed["hits"]["joint"]>canonical["hits"]["joint"])
        crossed["qualified"]=all(crossed["gates"].values())
    return arms


def avg(items):
    return statistics.mean(items) if items else None


def fmt(value):
    return "n/a" if value is None else f"{value:+.2f}"


def table_text(value):
    return value.strip().replace("|", "&#124;").replace("\r", "").replace("\n", "↵")


def sibling_rates(arm, kind):
    siblings = arm["planned"] - 1
    rates = []
    for forms in (CORE, FAR):
        hits = sum(arm["leak_counts"][kind][form] for form in forms)
        observed = arm["scored"] * siblings * len(forms)
        rates.append(f"{hits}/{observed}" if observed else "unmeasured")
    return " · ".join(rates)


def markdown(result):
    lines=["# GPT-2 XL wording and reversible ROME",
           "", "The study design uses the same three associations and two storage precisions on Apple M4. Each row has three planned edits. Wording success and exact-chain counts use all three planned edits. Sibling rates use observed probes, with 24 core and 12 far probes planned per arm and precision (two siblings per wording per edit). The crossed arm optimizes the canonical, noun-only and frame-only forms with different fixed context prefixes. Joint and both far forms are held out.",
           "", "|Precision|Arm|Canonical|Noun|Frame|Joint|Far 1|Far 2|New sibling leaks core / far|Kept known controls|Exact chain|Crossed criterion|",
           "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    for a in result["arms"]:
        passed=", ".join(k for k,v in a["gates"].items() if not v) or "pass"
        gate=passed if a["arm"]=="crossed" else "reference"
        hits="|".join(f'{a["hits"][f]}/3' for f in FORMS)
        lines.append(f'|{a["precision"]}|{a["arm"]}|{hits}|{sibling_rates(a, "new")}|{a["retained"]}/{a["known"]}|{a["complete"]}/3|{gate}|')
    lines += ["", "|Precision / arm|Observed initial joint absences|Baseline core / far sibling hits|Edited core / far sibling hits|",
              "|---|---:|---|---|"]
    for a in result["arms"]:
        absence = f'{a["initially_absent"]["joint"]}/{a["scored"]}' if a["scored"] else "unmeasured"
        lines.append(f'|{a["precision"]} / {a["arm"]}|{absence}|{sibling_rates(a, "baseline")}|{sibling_rates(a, "edited")}|')
    previous=[c for c in result["cells"] if c["arm"]=="canonical"]
    observed_canonical = [c["previous_A"] for c in previous if "previous_A" in c]
    reproduced = sum(all(comparison.values()) for comparison in observed_canonical)
    reproduction = (f'{reproduced}/{len(observed_canonical)} observed edits' if observed_canonical else 'unmeasured')
    lines += ["", f'Canonical agreement with the archived PR #8 edited full-state hash, original 18-probe logit hash and greedy token sequences across precisions: {reproduction} ({len(previous)} planned).',
              "", "## Free generation on the held-out construction", "",
              "|Precision / arm|Case|Edited canonical completion|Edited joint completion|First target token rank on joint, baseline → edited|",
              "|---|---|---|---|---:|"]
    for c in result["cells"]:
        label=f'|{c["precision"]} / {c["arm"]}|{c["case"]}|'
        if "forms" not in c:
            lines.append(label+"missing|missing|–|")
            continue
        joint=c["forms"]["joint"]
        lines.append(label+f'{table_text(c["forms"]["canonical"]["generated"])}|{table_text(joint["generated"])}|'
                     f'{joint["base_first_rank"]} → {joint["edited_first_rank"]}|')
    lines += ["","## Conditional target sequence scores","",
              "For each wording, the edit gain is edited minus original teacher-forced log probability of the full target sequence (natural-log units). Factorial contrasts difference these paired gains across wordings. A negative contrast indicates a smaller edit gain. Each mean uses the scored cells named in the audit.",
              "", "|Precision / arm|Canonical|Noun|Frame|Joint|Far 1|Far 2|Noun at for|Frame at phrase|Interaction|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in result["arms"]:
        vals=[a["paired"][f]["delta_logp"] for f in FORMS]+[a["factorial_delta_logp"][k] for k in ("noun_at_for","frame_at_phrase","interaction")]
        lines.append("|"+a["precision"]+" / "+a["arm"]+"|"+"|".join(map(fmt,vals))+"|")
    lines += ["","## Subject-local intervention","","α is the dot product of the final subject token's layer-17 activation and the learned key. Match adds (α_canonical − α_joint) times the value to this token of the joint prompt. Opposite uses the reverse sign. Each displayed Δ is compared with the native joint outcome in an identical four-row batch. The sham must reproduce that native batch. A change concerns this single site and intervention; other token positions and downstream computations also affect generation.",
              "", "|Precision / arm|Case|Canonical α|Joint α|Native / match / opposite phrase|Δ log P match / opposite|",
              "|---|---|---:|---:|---|---|"]
    for c in result["cells"]:
        if "hook" not in c:
            lines.append(f'|{c["precision"]} / {c["arm"]}|{c["case"]}|–|–|missing|–|');continue
        h=c["hook"];g=h["gains"];d=h["contrasts"]
        wins=" / ".join("yes" if d[k]["success"] else "no" for k in ("native","match","opposite"))
        lines.append(f'|{c["precision"]} / {c["arm"]}|{c["case"]}|{fmt(g["canonical"]["alpha"])}|{fmt(g["joint"]["alpha"])}|{wins}|{fmt(d["match"]["delta_logp"])} / {fmt(d["opposite"]["delta_logp"])}|')
    lines+=["","For available measurements, the [audit](audit.json) records decoded outputs, natural/forced token ranks, margins, sequence log-probability and log-odds changes, factorial contrasts, sibling leak IDs and whole-word scores. A complete chain requires the archived baseline state, original logits and original generations to match. It also requires source and receipt verification, plus equality of states, logit hashes, greedy tokens and wording scores across the no-edit, undo and next-edit comparisons. For each verified receipt, CPU replay rederives the stored write and applies serialized corrections against the pinned original layer. The three cases reuse previously studied assignments. [Frozen design](../../experiments/xl_paraphrase_plan.md)."]
    for c in result["cells"]:
        if "error" in c:
            lines.append(f'\nIncomplete: {c["precision"]} / {c["arm"]} / {c["case"]}. See the retained row and audit.')
        elif c["provisional"]:
            lines.append(f'\nProvisional: {c["precision"]} / {c["arm"]} / {c["case"]}. The audit retained the observed measurements pending the final arm summary.')
    return "\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,required=True)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path)
    args=parser.parse_args()
    data=audit(args.run,args.workspace)
    out=args.output_dir or args.run
    out.mkdir(parents=True,exist_ok=True)
    report=markdown(data)
    for name, content in (("audit.json",json.dumps(data,indent=2,allow_nan=False)+"\n"),("RESULTS.md",report)):
        path=out/name
        if path.exists():
            require(path.read_text()==content, f"existing output differs: {path}")
        else:
            path.write_text(content)
    print(report)


if __name__=="__main__":
    main()
