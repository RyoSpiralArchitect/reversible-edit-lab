# Reproduce the B protection study

## File-only check

From the repository root with Python 3.10+ and the project installed, use a fresh destination. The scorer needs NumPy. It never imports torch or loads a model. Git history is optional for this part.

```bash
d=results/20261218_guard_b
(cd "$d" && shasum -a 256 -c SHA256SUMS)
python -I scripts/analyze_guard_b.py --out work/recheck-guard
cmp "$d/analysis/paired.csv" work/recheck-guard/paired.csv
cmp "$d/analysis/summary.json" work/recheck-guard/summary.json
python -I -m unittest discover -s tests -p 'test_guard*.py' -v
```

With matplotlib and a Japanese sans-serif font, run `python -I scripts/plot_guard_b.py --out work/recheck-guard/comparison.png`. Font rasterization may vary.

The design was committed at `c11a708`, the sealed registration at `05522fb` and all state commitments at `471d56f`. Full history can establish the order of local commits. SHA-256 integrity alone does not authenticate a run or its timing.

## Evidence map

* [DESIGN.md](DESIGN.md) specifies the formulas, controls, denominators and two separate claims. [manifest.json](manifest.json) binds the implementation, the pinned prior study, the private factor files and a digest over question families and rendered probes. The design has no per-case selector. [prompts.json](prompts.json) contains the original bank bytes. [sealed.json](sealed.json) is its released envelope. The author could see this panel during design. The write process was denied file access to the vault, and its math only consumes original input factors and activations at three direct prompts.
* [writes.jsonl](writes.jsonl) fixes each arm's source updates, pre-state, local NumPy archive hash, token counts, C subject index, projection ranks, layer residuals and seven post-state hashes. All state hashes cover the three mutable MLP projection matrices in layer order. The base checkpoint fixes the remaining parameters. The pre-C weights are reconstructed from the prior B factors. The nearest and minimum-norm solutions are tested against independent least-squares solves.
* [observations.jsonl](observations.jsonl) stores one row per arm. Each bank has an independent pre-C reference and the seven post-C observations. Each observation contains 33 generated token lists and the decoded text of nine target probes. First-step diagnostics give B and C target log probabilities and the asked target's log margin over its strongest competitor. KL compares pre to post at step one over the full vocabulary in FP64 on CPU. The model worker checked text against token IDs and repeated pre-C measurements exactly. The offline scorer recomputes whole-word prefix hits, all 11 policy axes, intrusions, counts, medians, joint outcomes and policy failures. The full logits, hidden states and model weights are transient. Offline aggregation cannot independently reconstruct KL, margins or the activations.
* [analysis/paired.csv](analysis/paired.csv) lists every arm, bank and method. The `cohort` indicator uses the prior study's direct native substitution among previously correct B answers. The four exclusive outcomes are `rescued`, `recovered_B_only`, `persistent` and `other_wrong`. In contrast, `B_to_C` includes previously incorrect B answers. `B_para_lost_to_C` counts only pre-correct B wordings that turned into C. `B_para_rescued` counts original native wording intrusions that became correct B under each method. [analysis/summary.json](analysis/summary.json) groups by bank and editor/path. Integer axes are totals. KL columns use the median across arms of per-arm group medians. Contrasts are guard wins, ties and losses within the same arm. Each bank has 48 observations per method. Never pool the two copies of a direct question.
* For subsequent experiments retire this bank as well as both prior studies. The previous compiler's `exclude_runs` expects a compiler manifest with a cases dictionary. This intervention stores only case names in its manifest. Use the #15 study for the case definitions and add the normalized units and rendered questions from this envelope to the future compiler's excluded prompts. Independently review semantic overlap. The digest cannot certify semantic novelty.

## Replaying with a model

Use a separate full-history clone. Preserve a copy of the released prompts outside it, then start a local branch at `c11a708`. Follow the [previous reproduction guide](../20261218_edit_c_holdout/REPRO.md) for the original environment, upstream compatibility copy, pinned local GPT-2 and the ignored `work/20261218_edit_c_holdout/factors` cache. Its prepare stage produces the B and C factors. The 48 JSON and 48 NPZ files used here are local inputs and must match the registration for an exact replay. The validation path reassembles the original deltas and checks the effective update and state hashes too. A new environment or refitting can shift numerical outputs. Keep that evidence separate.

```bash
d=results/20261218_guard_b
model=/path/to/pinned-gpt2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p work/20261218_guard_b/vault
cp /path/to/released/prompts.json work/20261218_guard_b/vault/prompts.json
python -I scripts/run_guard_b.py register
git add "$d/manifest.json"
git commit -m 'Register the replay'
python -I scripts/run_guard_b.py write --model "$model"
git add "$d"/write.started.json "$d"/write.finished.json "$d"/writes.jsonl
git commit -m 'Lock all replay states'
python -I scripts/run_guard_b.py evaluate --model "$model"
cp work/20261218_guard_b/vault/prompts.json "$d/prompts.json"
```

Copy the released analyzer into the replay clone after evaluation and use a new output directory. Compare activation diagnostics, state hashes, IDs and aggregate readouts to this run. New registration times and Git hashes will differ. The worker uses macOS file access controls and an MPS device. A started marker without a matching finished receipt leaves an incomplete run. Do not retry on exposed wordings or choose another intervention after scoring.

The `exploratory` block in the summary records follow-up checks made after observing the outputs. It compares first C token IDs to native, lists complete C misses, separates same and different relations, and counts the remaining barriers among the 40 joint direct successes on the fresh bank. These fields do not affect either preregistered verdict.
