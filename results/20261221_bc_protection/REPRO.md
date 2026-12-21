# Reproduce the paired B/C protection experiment

## File-only verification

Use Python 3.10+ and NumPy from the repository root with a fresh destination. The scorer does not load a model, run an optimizer or require a Git checkout with full history.

```bash
d=results/20261221_bc_protection
(cd "$d" && shasum -a 256 -c SHA256SUMS)
python -I scripts/analyze_bc.py --out work/rechecked-bc
for f in arms.csv edits.csv facts.csv questions.csv summary.json; do
  cmp "$d/analysis/$f" "work/rechecked-bc/$f" || exit 1
done
python -I -m unittest discover -s tests -p 'test_bc*.py' -v
```

[Design](DESIGN.md) and scorer were frozen at `354e68b`. [Registration](manifest.json) at `1e4e2dd` binds source files, question and answer bytes, ordered renderings and the previous study. The input factor hashes are inherited from #16. Git history can establish the recorded sequence of local commits. Digests do not independently authenticate the operator or the time.

## Files and denominators

* [The bank](prompts.json) contains the primary 33 and 24 supplementary controls. [Its envelope](sealed.json) records the #14 target overlap for each factual question. The integer `prior14` flags a match to at least one normalized #14 target. The study also checks for matches to the current #15 target words. A new string can express a familiar concept. The author sees questions during design. The write job cannot access the private directory, and its math takes no evaluation labels or outputs. Retire this bank from subsequent prospective studies.
* [Write commitments](writes.jsonl) cover the varying projection weights in layer order. The pinned base fixes other weights. Each row has two B states, two native C states, four transformed C states, local factor commitments and layer diagnostics for B suppression and C retention at fixed pre-C inputs. The first bit controls B, the second C. The native C states document the original fit and are not extra comparison cells.
* [Observations](observations.jsonl) have the clean checkpoint, two B-only states and four post-C states per arm. Each B state was measured twice for exact identity including the full first-step log probabilities. The execution worker decoded IDs, retained all 57 texts and recorded accepted first-token log mass and KL values. The scorer verifies coverage, repeated token/text consistency, commitments and aggregations. The offline tables cannot reconstruct logits or hidden activations from continuations.
* [Arm scores](analysis/arms.csv) use the primary 33 for both diagnostics. Plain policy fields use the arm's own pre-C reference. Fields prefixed `chain_` use the unedited checkpoint. Each KL is the within-arm median of per-prompt KL(reference || output) in nats at step one. `B_before` scores the direct B question after B. [Edit probes](analysis/edits.csv) include all nine labels and allow direct matching of gains and losses.
* [Factual rows](analysis/facts.csv) are keyed by arm, cell and question. `clean` is the fixed eligibility bit, `before` the pre-C hit and `final` the post-C hit. `kept_B` and `kept_final` condition on clean correctness. `continuous` requires all three hits. `recovered` requires a hit, miss and hit. `kept_from_pre` conditions only on the pre-C state and is comparable within a fixed first bit. `B_changed`, `C_changed` and `chain_changed` use the corresponding two complete continuations. Log mass differences refer only to distinct accepted first tokens.
* [Per-question counts](analysis/questions.csv) and [totals](analysis/summary.json) retain zero support. `questions` in a factual group counts distinct clean-correct keys. Medians of arm-wise KL medians and medians of pooled factual KL values have different denominators. In `paired`, each transition label names the reference cell first and the comparison cell second. Gains and losses use the same arm and question. The interaction is in counts and equals the second-bit effect at B=1 minus that at B=0. Report the two panels and repeated arms as descriptive observations. Neither repeated questions nor repeated arms supply independent replications.

## Replay with a model

In a fresh full-history clone use the [#17 setup](../20261218_knowledge_protection/REPRO.md), including #15's exact local B/C factors and pinned CPU upstream. Keep the final prompt bytes outside the clone and start a local branch at `354e68b`. The original lock at `b97441f` followed CPU reconstruction of all 384 mutable state hashes. The local checker is optional for replay. To run it before evaluation copy the released checker after registration. No fact labels are needed for its pre-evaluation mode.

```bash
d=results/20261221_bc_protection
p=work/20261221_bc_protection
model=/path/to/pinned-gpt2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p "$p/vault"
cp /path/to/released/prompts.json "$p/vault/prompts.json"
python -I scripts/run_bc.py register
git add "$d/manifest.json"
git commit -m 'Register the replay'
python -I scripts/run_bc.py write --model "$model"
python -I scripts/check_bc_local.py --model "$model" --before-evaluation
git add "$d"/write.started.json "$d"/write.finished.json "$d"/writes.jsonl
git commit -m 'Commit the B and C write schedule'
python -I scripts/run_bc.py evaluate --model "$model"
cp "$p/vault/prompts.json" "$d/prompts.json"
python -I scripts/check_bc_local.py --model "$model"
python -I scripts/analyze_bc.py --out work/replayed-bc
```

The write job uses macOS file access controls and checks that opening the vault fails. FP32 CPU weight assembly and MPS eager inference use the prior software and hardware checks. Fitting the protected-B branch uses restored CPU weights, the original calibration covariance, seed 7 and 20 optimization steps per editor configuration with the upstream stopping rule. Exact reproduction requires the previous immutable inputs. Different optimizer outputs must be recorded separately. A started marker without its finished receipt indicates an incomplete stage. Preserve interruptions, do not add a fallback or choose a new variant after seeing the questions.

## Supplemental splits

After scoring, run the following for the descriptive [breakdown](analysis/breakdown.json). To render the figure add `--figure work/rechecked-bc/retention.png` with matplotlib and a Japanese sans-serif font installed.

```bash
python -I scripts/report_bc.py --out work/rechecked-bc/breakdown.json
cmp results/20261221_bc_protection/analysis/breakdown.json work/rechecked-bc/breakdown.json
```

The `subsets` object shows the primary geography, language and general questions separately from the additional probes. The `_no14` sensitivity omits exact normalized answer overlaps with the earlier synthetic triple table. `conditional_C` contrasts C off and on only at fixed B, conditional on a correct pre-C response. `detail` counts distinct edit cases with any passing arm and lists failed chain criteria among joint successes. All of these are descriptive. No threshold or verdict is derived from these supplemental outputs.

The supplemental `by_path` object aggregates both editors separately for replay and recomputation. Its paraphrase comparisons are paired by arm and exact wording and give gains and losses before and after C. The primary all-arm verdict is unchanged. The model readout was committed at `10b12e8`.
