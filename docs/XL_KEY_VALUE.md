# Reproduce the GPT-2 XL key and value context experiment

The [design](../experiments/xl_key_value_plan.md) compares four ways to give wording examples to ROME. The first arm label selects the examples used to compute the key. The second selects the examples used to optimize the latent target. Each component gets three rows. In the `canonical` condition all three use the original relation. In the `crossed` condition one row changes the noun and another changes the construction. Both retain the same prefixes, row order and unprefixed canonical first row. The author code initializes the target from that first row and computes the right factor from the optimized target using the canonical request and the **key actually computed in that edit**. Input records and optimizer logs are saved for both the initial and next edits.

## Prepare the inputs

From a full Git checkout, follow [Prepare the public inputs](XL_PARAPHRASES.md#prepare-the-public-inputs), including both calibration comparisons. This prepares the pinned GPT-2 XL weights and tokenizer, the layer-17 covariance and the verified upstream MEMIT compatibility copy. The audit reads the PR #9 control measurements at commit `b03e30f060c83958204d7ef481b8178254ff904c` and checks source files at each recorded run commit. The live study uses Apple M4 MPS, the versions in that guide and the following environment.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=0 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
workspace=work/wording-xl-inputs
published=results/20261203_xl_key_value
```

## Audit the published primary records

```sh
.venv/bin/python -I -B scripts/report_xl_key_value.py \
  --run "$published" --workspace "$workspace" --output-dir work/key-value-xl-published-audit
cmp work/key-value-xl-published-audit/audit.json "$published/audit.json"
cmp work/key-value-xl-published-audit/RESULTS.md "$published/RESULTS.md"
```

The offline audit reconstructs each edited layer from the pinned original and serialized factors, applies the saved correction, and checks the restored bits. The recorded live forward passes supply the full-model and first-logit hashes and greedy token IDs. A tokenizer independently decodes those IDs. Missing observations stay in the planned denominator. An unfinished arm can supply provisional measurements. Only finalized rows with verified restoration and an independent, state-changing next-edit reference count as completed chains.

## Audit the published common-batch supplement

Run the primary audit above and the following command to check both parts of the published study. The supplemental audit needs the pinned tokenizer, the tracked primary and common-batch records, and the recorded source commits. It reads the public receipts and uses CPU only.

```sh
.venv/bin/python -I -B scripts/audit_xl_construction.py \
  --run "$published" --workspace "$workspace"
```

The JSON on stdout reports the four own-target hit counts for each arm and the differences between batch shapes. It checks case and prompt order, both manifests, each edited and restored state against its primary record, each saved receipt, and the baseline repeat. The supplement saved the repeat's first-logit hash and its equality flag. Raw second-pass probes are available only for the primary no-edit repeat. The audit re-scores the greedy IDs, compares the recorded teacher-forced ranks and log probabilities token by token, and recomputes the four contrasts and their interaction. The published denominator is 12 baseline and 144 edited prompt comparisons per precision.

## Run fresh edits

Use a new output directory. The runner creates one directory per precision and refuses to overwrite it.

```sh
fresh=work/key-value-xl-fresh
for precision in bfloat16 float32; do
  .venv/bin/python -I -B -u scripts/run_xl_key_value.py \
    --precision "$precision" --workspace "$workspace" --out "$fresh"
done
.venv/bin/python -I -B scripts/report_xl_key_value.py \
  --run "$fresh" --workspace "$workspace" --output-dir work/key-value-xl-fresh-audit
```

Two storage precisions × four conditions × three fixed associations give **24 edit → undo → next-edit chains**. Every chain freshly optimizes both edits with the frozen covariance, seed 7 and the same optimizer settings. After undo, it compares the full state, first-step logits and greedy token sequences with baseline. After the next edit, the reference is the independently optimized direct edit of the next case in cyclic order. The two diagonal conditions also reproduce the earlier editor configurations and are checked against archived observations.

The original 18-question panel and the 18-row batch of six wordings per project retain their PR #9 geometry. A third batch contains the two added questions for each project. The primary endpoint is an eight-token greedy continuation beginning with the complete target phrase at a word boundary on the unseen joint wording. Per-token ranks and teacher-forced target log probabilities locate partial successes. Unrelated control answers and target leakage to sibling projects track the specificity of each edit on these probes.

## Check the construction contrast in one common batch

The [supplemental design](../experiments/xl_key_value_batch_check.md) puts the canonical, code, fronted and fronted-code questions for all three projects in a single 12-row batch. This optional check replays the stored factors on MPS, verifies the edited layer, scores the prompts, and restores the original weights from the serialized correction. It uses a fresh output directory and performs no further ROME optimization.

```sh
common=work/key-value-xl-common-batch
for precision in bfloat16 float32; do
  .venv/bin/python -I -B -u scripts/check_xl_key_value_construction.py \
    --precision "$precision" --workspace "$workspace" --run "$fresh" --out "$common"
done
```

To replay the recorded study, set `--run "$published"` and use another fresh output path. The primary joint wording was held out from both optimizers. The three associations and diagonal results were already known from PR #9. The fronted wording changes punctuation, capitalization and the words preceding the project name together, so the contrast measures this construction as a whole. Read each precision separately. Outputs for this fixed question set support a bounded comparison of the two context choices.
