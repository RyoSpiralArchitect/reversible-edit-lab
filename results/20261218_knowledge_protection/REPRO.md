# Knowledge protection study

## Verify without a model

From the repository root with Python 3.10+ and NumPy installed, use a fresh destination.

```bash
d=results/20261218_knowledge_protection
(cd "$d" && shasum -a 256 -c SHA256SUMS)
python -I scripts/analyze_knowledge.py --out work/recheck-knowledge
for f in arms.csv facts.csv questions.csv summary.json; do
  cmp "$d/analysis/$f" "work/recheck-knowledge/$f" || exit 1
done
python -I -m unittest discover -s tests -p 'test_knowledge*.py' -v
```

[Design](DESIGN.md) and code were frozen at `45ac222`, the [registration](manifest.json) at `1646964` and the [writes](writes.jsonl) at `cb13723`. The latter contains FP32 weight hashes for every method, commitments to private projected key files and calibration response energies (squared norm of the normalized rows times each key, before casting). Fixed-input layer diagnostics give norm ratios, B residuals and C response errors relative to native C, following #16. Commit order requires the full Git history. Hashes alone cannot attest timing.

[Question and answer bytes](prompts.json) expand to the [released envelope](sealed.json). The author saw the questions at design time. A macOS file access rule denied the projection process access to the private directory. The methods used only the already public calibration prompts, the same source parameters and the previous direct-input capture. The labels were only used to read out the probability of acceptable initial tokens and to score generated text. No generated answer was used to compute a write. Retire this bank and its 12 control subjects for subsequent prospective work.

[Observations](observations.jsonl) have one record per arm. Each contains the original model, the B-only pre-C reference and all six post-C outputs. The pre-C reference was repeated and checked for exact identity including first-step log probabilities. First-step KL is measured in nats from pre-C to post-C. For a multi-token answer, the log mass of its first token alone does not establish a correct response. Full logits and activation tensors are transient. Offline validation checks stored KL, log mass, state commitments, repeated token/text consistency, reference IDs, coverage and scoring. It cannot recompute logits from stored continuations.

* [arms.csv](analysis/arms.csv) gives direct and wording prefixes, B intrusions, old-A returns, changed continuations and group median KL. The reference for substitutions and recoveries is the #16 guard as measured on this fresh panel.
* [facts.csv](analysis/facts.csv) gives one row per arm, method and question. `eligible` fixes membership at pre-C correct. `win` is a previously correct answer preserved by the method but lost by the reference. `loss` is the reverse. `gained` starts with a pre-C error. `changed_retained` still has an accepted prefix despite different tokens. `delta_logmass` is post minus pre, using distinct accepted initial token IDs.
* [questions.csv](analysis/questions.csv) groups by question and method. [summary.json](analysis/summary.json) gives all-arm and editor/path counts, medians of arm-wise KL medians and the fixed verdicts. The same 24 controls recur across arms. A clean answer repeated across arms is a common reference. Correctness is a case-sensitive leading-answer test under the registered list and punctuation rule.

## Model replay

In a fresh full-history clone use the [#16 reproduction environment](../20261218_guard_b/REPRO.md) and the original #15 factor cache. Keep a copy of the released prompts outside the clone. Start on a new branch at `45ac222`. The runner checks the source, checkpoint, dependencies, previous factors and reference hashes, so a materially different fit needs a separate experiment.

```bash
d=results/20261218_knowledge_protection
model=/path/to/pinned-gpt2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p work/20261218_knowledge_protection/vault
cp /path/to/released/prompts.json work/20261218_knowledge_protection/vault/prompts.json
python -I scripts/run_knowledge.py register
git add "$d/manifest.json"
git commit -m 'Register the replay'
python -I scripts/run_knowledge.py write --model "$model"
git add "$d"/write.started.json "$d"/write.finished.json "$d"/writes.jsonl
git commit -m 'Lock the six methods'
python -I scripts/run_knowledge.py evaluate --model "$model"
cp work/20261218_knowledge_protection/vault/prompts.json "$d/prompts.json"
```

Copy the released analyzer into the clone after measurement and score to a new directory. Registration times and commit identifiers will differ. Preserve incomplete runs and exclude exposed questions from future prospective tests.

## Supplemental paired analysis

[transitions.json](analysis/transitions.json) is a post-measurement breakdown by question group and joint/pass transitions. The first bit is the #16 guard, the second is mixed. The clean-correct subset fixes the denominator at the unedited checkpoint, so its pre-C count directly measures attrition before the intervention. This breakdown does not modify any verdict.

```bash
python -I scripts/report_knowledge.py --out work/recheck-knowledge/transitions.json
cmp results/20261218_knowledge_protection/analysis/transitions.json work/recheck-knowledge/transitions.json
```

Add `--figure work/recheck-knowledge/retention.png` to the report command for the figure. This optional output needs matplotlib and a Japanese sans-serif font.
