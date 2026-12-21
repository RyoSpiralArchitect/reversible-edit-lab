# Reproduction and safeguards

[Contract](../../docs/EDIT_C_HOLDOUT.md) · [Compiler specification](../../docs/HOLDOUT_COMPILER.md) · [Stimulus pools](../../experiments/edit_c_holdout.json)

## Read-only verification

Run from the root of the finished checkout with Python 3.10 or later. These steps do not need torch, the upstream editor, the model, a GPU or a full Git history. Use a new destination. The recorded CSV and JSON must match byte for byte.

```bash
d=results/20261218_edit_c_holdout
(cd "$d" && shasum -a 256 -c SHA256SUMS)
python -I scripts/score_holdout.py --out work/independent-score
cmp "$d/analysis/decisions.csv" work/independent-score/decisions.csv
cmp "$d/analysis/summary.json" work/independent-score/summary.json
python -I scripts/report_holdout.py --csv work/independent-score/native.csv
cmp "$d/analysis/native.csv" work/independent-score/native.csv
python -I -m unittest discover -s tests -p 'test_holdout*.py' -v
```

The scorer replays both selectors using the #13 policy and checks the choices with the independent frontier implementation from #14. It reconstructs the scheduled test set, joins observations by arm and selected state, then recomputes all 11 axes and before/after old-A indicators from saved output. It does not choose on test scores. Prefix text was checked against token IDs by the live worker. Logits are transient. An offline reader can check first-step KL coverage, finiteness and aggregation, but cannot derive KL from continuations.

Add `--figure work/independent-score/outcomes.png` to the report command for the static chart. That option needs matplotlib and a Japanese font such as Hiragino Sans or Noto Sans CJK JP.

## How to read the files

1. `manifest.json` binds the run, generation seed, ordered case and prompt identities, editor and model pins, runtime, grid, development data, family inventory, exclusions, code, policy and sealed digests. The SHA-256 of the original bank bytes is `bank_sha256`. The digest `sealed` binds the compact UTF-8 JSON serialization of the ordered bank, normalized IDs and per-case rendered digests. Use `holdout_plan.fingerprint` for this serialization. `prompts.json` is the released original file. `sealed.json` is the expanded envelope. The templates and probe order can be expanded with `reversal_design.probes(case, bank)`.
2. Each line in `rollback.jsonl` attests an arm's full base, A, undo-B, independent-B, pre-C and native C state and effective B and C update digests. `development.jsonl` contains every dose, the arm's own before-C token reference, target probe text and prefix decisions, first-token KL(pre || post) for each question in nats, and the composed state hash. Hashes of the three variable projection matrices are in layer order. The pinned base fixes the remaining weights. Historical rows are labeled archived. Their raw outputs are compared to PR 13 and their state receipts to PR 14. They are never counted as new edits.
3. `ledger.json` contains 72 arm entries with 36 candidate failure lists per selector, plus 144 explicit decisions. `lock.json` binds both the serialized ledger and exact file bytes. `evaluation.jsonl` records only the distinct selected states with their path-specific pre-C reference. The same choice by both selectors shares one measurement. Blank test values in `analysis/decisions.csv` are never imputed. An abstention contributes no success to the scheduled denominator.
4. `analysis/summary.json` reports independent panels. For each editor, the counts split by path and selector. `selected` counts all chosen doses, `measured` counts available test measurements, `decisions_measured` includes abstentions. In paired results `order` is left/right, `wins` is left better, tied, right better, with directions from the original analyzer. `values` gives totals, except for medians of group medians on the KL axes. `selection` counts both selected (11), left only (10), right only (01) and neither (00). `change_masks` applies the same two bits to per-prompt changes on paired selections. Compare within the same case and editor. Conditioning on selected interventions changes coverage.

### Descriptive check for a future single-pass edit

Use the already registered development point C gain 1 and B boost 0 to count direct passes without compensation. An unmodified state is evaluated on the test bank only when a selector already chose it. Count the resulting observed passes separately. No additional policy, dose or prediction is authorized by this descriptive check. It cannot estimate unconditional held-out performance of using that state everywhere.

## Replaying with a model

The recorded run used an Apple M4 with the pinned GPT-2 and #12's [isolated Python environment and compatibility copy](../20261217_selective_replay_edit_c/REPRO.md). Use a new local clone with full history. From the final revision copy `results/20261218_edit_c_holdout/prompts.json` to the ignored path `work/20261218_edit_c_holdout/vault/prompts.json`. Check out a new branch at the pre-registration implementation `2bc5f65`. The source and plan must be committed. Use the same model pins. The hashes of source files in the manifest are checked at each stage. The optional CPU verification adapter lives on the final revision and can be copied into the replay clone after registration. Run `python -I scripts/check_holdout_states.py --model "$model"` between search and lock to rebuild the FP32 matrix hashes without a new forward pass. It binds the #14 verification helper to this case list and the local factor cache.

```bash
d=results/20261218_edit_c_holdout
model=/path/to/pinned-gpt2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
python -I scripts/prepare_factual_upstream.py /path/to/clean-memit work/upstream
python -I scripts/run_holdout.py compile --model "$model"
git add "$d/manifest.json"
git commit -m 'Register the replay and its sealed digest before editing'
python -I scripts/run_holdout.py prepare --model "$model"
python -I scripts/run_holdout.py search --model "$model"
python -I scripts/run_holdout.py lock
git add "$d"/{prepare.started.json,search.started.json,search.finished.json,lock.started.json,development.jsonl,rollback.jsonl,ledger.json,lock.json}
git commit -m 'Freeze both panels before a single evaluation'
python -I scripts/run_holdout.py evaluate --model "$model"
python -I scripts/score_holdout.py --out work/replayed-score
```

Prepare and search may run concurrently, as in this run. The GPU consumer waits on checksummed factor receipts released by atomic rename. On this Mac `sandbox-exec` denies the preparation, search and lock processes read/write access to the vault, including child processes. Each guarded process checks that opening the bank fails. The processes do not need the bank to generate a schedule. The author can see the bank at preflight. This local boundary cannot prevent a person from copying questions elsewhere, modifying history or manually starting a different experiment.

The first introduction of the manifest must immediately follow the pinned code revision. The first introductions of the development outputs and lock must occur together in a later commit. The evaluator checks the working bytes and committed bytes against those introductions. Preserve commits for provenance. File-only audit also works on the final tree after a squash, but a squash alone does not establish stage order.

## New independent panels and failures

This run's prompts are retired after release. For another study supply `--plan experiments/your_plan.json` to every step. Choose a new run ID, relation-valid human-reviewed pools and aliases. List all further completed compiler run IDs under `exclude_runs` to retire their entities and prompts as well as the built-in historical registry through PR 14. Use the same schema as `prompts.json` for **different** unused materials. Keep their only local copy under the new private vault. Confirm semantic template and topic separation manually, including meaning-equivalent aliases. Normalization alone cannot certify semantic novelty. Never reuse a technically failed run's exposed prompts.

Each stage uses exclusive creation. A failure during execution leaves the marker, any completed rows and a failure note. Keep the initial failure. If scoring was interrupted after a lock and the available sealed observations form a valid prefix, use `score_holdout.py --partial --out <new-folder>`. Missing selected states contribute only to the upper bound. Comparisons involving them are withheld. A malformed record, mixed reference, nonfinite KL or extra dose invalidates the input. A failure before the decision lock cannot support a held-out comparison.
