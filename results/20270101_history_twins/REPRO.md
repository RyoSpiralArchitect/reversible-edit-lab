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

## Supplemental checks and descriptive probes

Run these from the completed release tree with the same Python as the offline scorer. Omit `--git-history` in a shallow checkout. The last two commands require Matplotlib and draw paired outcomes and old-target ranks.

```sh
python -I scripts/audit_history_twins.py --git-history
python -I scripts/contrast_history_twins.py
python -I scripts/compare_history_rounding.py
python -I scripts/readout_history_twins.py
python -I scripts/check_history_ranks.py
python -I scripts/plot_history_twins.py --out work/recomputed-twins/paired.png
python -I scripts/plot_history_twins.py --ranks --out work/recomputed-twins/ranks.png
```

- The geometry audit checks 96 earlier and 64 new matched layers. At the first edited layer all five methods receive the same input. It checks the donor's measured projection there. Later layers can diverge. At every layer let p be A's signed parallel component, q the magnitude of its perpendicular part and e the separation of actual and matched increments. The projection of the true A onto the donor's unit perpendicular is r = q − e²/(2q). For any unit donor direction with parallel coordinate x, its inner product with A must equal p x + r √(1 − x²). The audit bounds that expression over −1 ≤ x ≤ 1 and uses the measured x at the first layer.
- [Previous rounding](analysis/previous_rounding.csv) concerns the 48 earlier conditions only. It counts FP32 elements with different numerical values in the edited projections after each step. Hashes cover all three mutable projections, even in ROME. Numeric counts ignore any signed-zero-only differences. The numbers are checked against the state references. For local remeasurement only, supply the earlier local archives and run `python -I scripts/compare_history_rounding.py --model "$model" --out work/recomputed-twins/previous_rounding.csv`. Compare that file with the archived one.
- [Factor contrasts](analysis/first_layer.csv) compare the two histories **before the replay transform**. Each row records SHA-256 digests of the original columns at the first edited projection. For differences s and t between the two A and two B output columns, respectively, `aa`, `ab`, `bb` and `ss` are s·s, s·t, t·t and (s+t)·(s+t). Check the shared input column, cosine and ratio ||s+t||/||t||. This is the distance ratio for unrounded rank-one products with a common input column. It does not describe the whole model. The first-layer contrasts were explored after fitting A/B.
- The [old-city readout](READOUT.md) uses [scalar scores and ranks](analysis/readout.csv). Neither this analysis nor the factor contrasts had a role in the registered predictions. After observing this result, a [second calculation](analysis/ranks.csv) checked the two candidate scores and all three ranks with an explicit vocabulary lookup, a unit B column and matrix multiplication. It added the reversed B direction and applied the same diagnostic to the earlier 48 conditions. This step uses the earlier native B response and B/C archives. A further control holds the response fixed in the new pairs and projects out the B column from the other history in the same group (same editor). This is only a change of the offline readout. The extra columns are blank for earlier cases, which lack these alternative histories. It is an exploratory archive comparison. Matching projections, predicting the token with a dot product and generating the city in an answer are distinct outcomes. The supplementary scripts were added after registration and are unnecessary for a new registered run.

For a deeper audit in the original environment with the **local** logs, factors, response vectors, pinned tokenizer and cached model, start with a fresh `r`. File-only users cannot independently derive these measurements from the public digests.

```sh
set -eu
d=results/20270101_history_twins
r=work/recomputed-twins-local
mkdir "$r"
python -I scripts/audit_history_twins.py --git-history --model "$model"
python -I scripts/contrast_history_twins.py --extract "$r/first_layer.csv"
python -I scripts/readout_history_twins.py --model "$model" --out "$r"
for f in first_layer.csv readout.csv readout.json
do
  cmp "$r/$f" "$d/analysis/$f"
done
```

With the previous native-precision archives present as well, run `python -I scripts/check_history_ranks.py --model "$model" --folder "$r"` after extracting `readout.csv`. Compare `"$r/ranks.csv"` to `"$d/analysis/ranks.csv"`.

The extra audit verifies counts and hashes of fit logs, checks that the original B columns used for the C fit are unchanged, compares stored response columns byte-for-byte, reconstructs the 320 post-write projection states by multiplying columns with NumPy and adding in FP32, and re-decodes all token IDs. It runs no forward pass. None of these checks authenticates the actual process or supplies a new replication.
