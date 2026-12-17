# Reproduction and file guide

Read [design](DESIGN.md), [results in Japanese](README.ja.md) and [prospective validation](../../docs/EDIT_C_HOLDOUT.md). Paths below start at the repository root. All output directories must be new. The archive is PR #12 at `cc1a7d6a840cb84b3ce8c809eba4d7fe87a22fcf`.

## Audit without a model

Python 3.10+ standard library is sufficient. The first two commands after setup work with just the historical data. Supply the device directory to add the MPS panels. The CPU pilot result in the new run matches the original byte for byte, so the device directory references that file by hash instead of duplicating it.

```bash
a=results/20261217_selective_replay_edit_c
d=results/20261217_edit_c_pareto
mkdir -p work
python -I scripts/audit_edit_c_followup.py "$a" --refinement "$a/refinement" >work/rechecked.txt
cmp "$a/FOLLOWUP-AUDIT.txt" work/rechecked.txt
python -I scripts/analyze_edit_c_pareto.py --out work/archive-only
python -I scripts/analyze_edit_c_pareto.py --device "$d/device" --out work/paired
cmp "$d/analysis/candidates.csv" work/paired/candidates.csv
cmp "$d/analysis/summary.json" work/paired/summary.json
python -I -m unittest discover -s tests -p 'test_edit_c_pareto.py' -v
```

The optional plot command uses matplotlib (3.11.2 here). The full repository suite uses the project with its compression extras installed.

```bash
python -I scripts/plot_edit_c_pareto.py work/paired --out work/figures
python -m unittest discover -s tests -v
```

## What the analyzer reads

- **Saved.** Each `grid` has first-token flags and a joint direct whole-word flag. Only a positive joint flag certifies both individual passes. Full measurements come from the native diagonal at (1, 0) when on-grid, `scale_only` and `scale_and_boost`. Identical doses are checked and counted once per arm. Cross-source C tensors are outside both native sweeps. The repeated native control in the refinement lies outside its grid. Keep the two searches separate even at overlapping doses.
- **MPS.** Each line of [mps.jsonl](device/mps.jsonl) identifies grid, editor, fixture, C and path. Join prompt IDs to `probes` and `targets` in the corresponding historical line. Each arm records pre-C IDs and target-probe text, then every gain's IDs, target-probe text and per-probe KL. The full first-step logits are transient. The reader checks source and device hashes, grids and arm coverage, then reconstructs prefixes and change masks and aggregates KL. It does not regenerate distributions or decode IDs. Compare [device provenance](device/device.json) and [pilot provenance](device/run.json). The pilot's scope field describes the CPU stage.
- **Scoring.** A whole word is the leading-space target followed by end of string or a delimiter accepted by the original audit. B and C use three paraphrases each. A return requires absent before and present after on its direct template. The policy additionally rejects persistence. Compare all generated IDs against each path's own before-C IDs. Geography and language contain six prompts each, far contains twelve. KL is the median within a panel of first-token KL(pre || post) over the full vocabulary, in nats. Generation changes are unlabeled. No other C source or common base is substituted as a reference.

For reruns the reader requires six tokens or an earlier terminal GPT-2 EOS. It rejects any token after EOS. The analyzer compares decimal gain costs exactly, then breaks ties by lower B boost and lower C gain. Only the archived choice check and the display order of the stored dominator lists use the original binary floating-point convention. The recorded choices, CSV and summary reproduce byte for byte.

## Read the output

- [candidates.csv](analysis/candidates.csv) has one row per source × grid × editor × A/B × C × path × dose. `stale` is reuse and `fresh` recomputation. The separate first-token screen is archived only. Empty numeric fields mean unmeasured or undecidable. A zero is observed. Filter `complete=1,front=1` for the within-path observed frontier or `pooled_front=1` for the two-path frontier in the same cell. Neither flags a globally best gain. All original grid points, including direct failures, are in the search for nondominance. The selector uses the feasible subset. `violations` lists all failed checks for complete rows. To explore other budgets use a copy of [policy.json](policy.json) and `--policy`. A changed digest is marked in the report.
- [summary.json](analysis/summary.json) breaks out coverage, missing axes and per-case decisions. `observed_pick` describes only measured joint passes. If some joint passes lack axes, the policy verdict is `unresolved`. When all joint passes are measured and none qualifies, it is `abstain`. A technical omission cannot serve as a clean failure or success.
- `same_gain` pairs matching gains within each cell. `both_joint_same_gain` also requires both paths to pass both direct tests. `baseline` and `constrained` match cells after per-path selection. `stale_policy` and `fresh_policy` compare the baseline to the new rule within a path. Only paired complete vectors contribute to these comparisons. `n` is the pair count. `wins` lists first better, tied, second better according to the objective direction. `values` lists totals or, for KL, medians of panel medians in `order`. Mask keys are two bits in that order (1 = changed). `joint_by_gain` uses all matched gains, with 1 = joint pass. `drift_*` compares device and archive at matching coordinates only.
- To measure missing historical axes one needs a new, separately labeled run. Save all per-probe continuations, targets, own pre-C references and KL for each point, including failures. No backfill from neighboring doses, one-token prefixes, other paths or averaged KL. The new device panel supplies these observations for the same historical questions. Independent validation still needs the sealed materials in the contract.

The editor-specific table in the Japanese report restricts the primary MPS cells to each editor before computing `both_joint_same_gain`. Its near column sums geography and language changes. The regression test `test_editor_specific_pairs_in_the_report` rebuilds both rows.

## Fresh MPS measurement

Use the pinned GPT-2 directory, compatible MEMIT checkout, installed project and [environment](../20261217_selective_replay_edit_c/REPRO.md) from the CPU run. Use Python 3.12.6 with the historical [lock](../20261217_selective_replay_edit_c/requirements.lock) on an MPS-capable Mac. The recording used commit `f9150382f94a68045dbab441c0df3279bb1a412e`. From the PR checkout run

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 \
python -I scripts/measure_edit_c_grid.py --model-dir /path/to/pinned-gpt2 \
  --upstream /path/to/compatibility-copy --out work/new-mps
python -I scripts/analyze_edit_c_pareto.py --device work/new-mps --out work/new-analysis
```

The pilot verifies model and editor file hashes, bitwise undo, independent B agreement and no-C repeats. The callback checks each native post-state against the old pilot. Rebuild each candidate from its own pre-C FP32 weights on CPU, add C then the B boost, and copy the changed parameters into the MPS replica. Run greedy generation on GPU with causal right padding, projecting each last real position, no KV cache, up to six tokens or EOS. Compute first-token log-softmax and KL in CPU FP64. This is a separate numerical measurement. A matching CPU pilot is required here and cross-device scores may differ.
