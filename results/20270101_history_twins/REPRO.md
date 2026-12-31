# Recheck the same-subject histories

## Public files

From the repository root with Python 3.10+ and NumPy, use a fresh destination.

```sh
set -eu
d=results/20270101_history_twins
r=work/recomputed-twins
(cd "$d" && shasum -a 256 -c SHA256SUMS)
python -I scripts/score_history_twins.py --out "$r"
for f in arms.csv groups.csv summary.json
do
  cmp "$r/$f" "$d/analysis/$f"
done
python -I -m unittest discover -s tests -p 'test_*twins*.py'
```

With the original full Git history, add `--git-history` to the scorer to check each stage against its immediate parent and the question publication commit. File-only verification checks the design, fixed pools and aliases, case pairing, the question digest and rendered prompts, the controls, the ordered receipts, source and state references, layer geometry, complete observations, labels, diagnostics and comparisons. Git timestamps and checksums are neither external registration nor independent execution evidence. The archived continuation IDs were decoded with the pinned tokenizer during evaluation. No full logits or model weights are distributed.

## New and reused inputs

The edit requests are synthetic. [Entity pools](../../experiments/history_twins.json) are assigned deterministically without score feedback using SHA-256 sorting seeded by 20270101. [Registration](registration.json) records the cases in order. Within each group, the two A cities differ, while B and C requests are identical. In both histories the recipient has its **own** B and C factors. Every counterfactual on that recipient uses the same B and C. The other A comes only from the paired history with the same editor.

[Seven forms](questions.json) produce 56 distinct new edit probes (one old-A question and six paraphrases across eight groups). The standard direct templates, two blocks of controls and answer lists are inherited from [#19](../20261221_single_pass/prompts.json). Control reuse permits comparison but limits claims about general preservation. The disjointness and alias checks concern documented experimental stimuli and do not test what the model saw in pretraining or every possible semantic paraphrase.

[Arm rows](analysis/arms.csv) include clean-eligible counts, continuous correct answers, changes and median KLs. [Group rows](analysis/groups.csv) pair replay with four controls, separately for both editors and both phases. Each group combines both histories × three paraphrases. [Totals](analysis/summary.json) include paired same-question gains and losses and signed group counts. The first-token margin and KL summaries are medians of condition medians. Diagnostic-v1 uses only the primary block. All 48 controls enter the other pooled metrics. No threshold was refit.

## Model replay

The pre state installs only B from the joint B/C solve, whose inputs include both requests and targets. Only the B output vector is computed without C, in a separate preparation pass before any C fit. The compact replay uses the prepared vector, the recipient B/C factors and both requests. The two mutable-weight hashes per history compare the B component alone and the full B/C update.

Use a fresh worktree at the pre-registration design revision (`registration.json` field `commit`) on a new branch. Set `release` to a revision containing the published questions. Provide the exact [model and upstream pins](../20261221_single_pass/REPRO.md) and current registered M4 runtime. No earlier private edit factors are required. The CPU fit logs, raw arrays and temporary states are local only. Do not copy the existing results over a new run.

```sh
set -eu
d=results/20270101_history_twins
p=work/20270101_history_twins
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p "$p/vault"
git show "$release:$d/questions.json" > "$p/vault/prompts.json"
for step in register history compile addition compact write evaluate
do
  python -I scripts/run_history_twins.py "$step" --model "$model"
  git add "$d"
  git commit -m "Reproduce twins $step"
done
python -I scripts/score_history_twins.py --git-history --out work/recomputed-twins
```

The worker blocks the private form directory for the intervening stages. The compact process also blocks access to the A/B archive and fit logs. In the original study the forms were released only with the readout. In a reproduction from the published archive the researcher can already know them. Reproduction checks consistency. It cannot provide a second independent sample.
