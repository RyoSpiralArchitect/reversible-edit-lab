# Reproducing the history-direction and precision checks

## From the public archive

Use Python 3.10+ and NumPy from the repository root. These checks do not load a model or require Git history. Use a new destination. The historical stage recovery and local-array checks are separate.

```sh
set -eu
d=results/20270101_local_history
n=results/20270101_history_precision
r=work/check-history
mkdir -p work && mkdir "$r"
(cd "$d" && shasum -a 256 -c SHA256SUMS)
(cd "$n" && shasum -a 256 -c SHA256SUMS)
python -I scripts/tabulate_local_history.py --out "$r/scores"
python -I scripts/audit_native_history.py --out "$r/native"
cmp "$r/scores/arms.csv" "$d/analysis/arms.csv"
cmp "$r/scores/summary.json" "$d/analysis/summary.json"
cmp "$r/native/precision.json" "$n/analysis/precision.json"
python -I scripts/check_history_release.py
python -I -m unittest discover -s tests -p 'test_*history*.py'
```

Use the [export adapter](TABULATION.md) to check Git names separately from SHA-256 values. With the original **full** Git history add `--git-history` to the release checker. It checks both source registrations and the predecessor chain for each stage. The first preparation stopped before writing the second row. See [the retained interruption](initial/interruption.json) and [the precision amendment](PRECISION.md). The first completed row is byte-identical in the resumed file. The failed preparation cost one extra B-only forward, charged separately. No directional or memo readouts preceded the amendment.

## Reading the numbers

- [Protocol](DESIGN.md), [precision-aware registration](precision-registration.json), [B-only preparation](prepare.jsonl), [compact locks](compact.jsonl), [other locks](write.jsonl) and [all 51,984 continuations](evaluate.jsonl). Each of the 48 arms has one clean and nine pairs of pre/post states. The three mutable MLP projection tensors determine each state hash. The readout checks all keys, every pre/post hash, leading word labels, KL coverage, first-step fields and text consistency. Full logits are not archived.
- [Scores](analysis/arms.csv) are per condition. In [summary](analysis/summary.json), `replay_vs` counts gains/losses of actual replay against its named comparator on exactly matched keys. `B_pre`, `B_final` and `C_final` are paraphrase hits, paired per question. Overall margins and pooled-control KLs are medians of arm medians. Diagnostic-v1 uses the primary block. Both control blocks enter near/far eligibility, continuous retention and final changes. A generation change alone is not a wrong answer.
- The [separate native-precision check](../20270101_history_precision/DESIGN.md) compares hashes, not new generations. Its [column-level report](../20270101_history_precision/analysis/columns.csv) needs local arrays to regenerate. The four fields ending in `_fp32` compare columns of the original FP32-memo experiment with replay in their actual installation dtypes. `cast` compares the native vector cast to FP32 with the first saved memo. `native` compares the native vector directly with the regular replay B output column. A match means identical bytes, shape and dtype.
- Local SHA-256 receipts and Git history document consistency and ordering. They cannot authenticate the operator or reconstruct missing private arrays. No original archive, adoption threshold or past decision was changed.

## Extra checks with local data

Point `model` at the pinned GPT-2 snapshot. The release checker uses only its local tokenizer after verifying the file pins. With the local archives from both studies check the additional columns.

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -I scripts/check_history_release.py --git-history --model "$model"
python -I scripts/audit_native_history.py --local --out "$r/columns"
cmp "$r/columns/columns.csv" "$n/analysis/columns.csv"
```

## Re-running on MPS

The private inputs are the 48 **stale** ABC arrays from the [#19 reproduction](../20261221_single_pass/REPRO.md), with the original digests. The additional column check needs its locked arrays too. These and the model are not distributed. Use the same pinned upstream at `work/upstream`, local snapshot, deterministic M4 worker and runtime in the precision-aware registration. The system version differs from #19. Do not write into the original checkout.

Make a separate clean full-history worktree at `1deca96` on a new branch. That version retains the initial registration and interruption, and includes the correction before its new registration. Provide the inputs under `work/20261221_single_pass/factors/`. Set `release` to the revision containing these instructions. Generated files have new timestamps and commits. Do not use `--resume-first` on a clean run.

```sh
set -eu
d=results/20270101_local_history
n=results/20270101_history_precision
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
for step in register prepare compact write evaluate
do
  python -I scripts/run_local_history.py "$step" --model "$model"
  git add "$d"
  git commit -m "Replicate history $step"
done
git restore --source="$release" -- scripts/tabulate_local_history.py
git add scripts/tabulate_local_history.py
git commit -m 'Include the identifier adapter for export'
python -I scripts/tabulate_local_history.py --out work/recomputed-history
git restore --source="$release" -- scripts/run_native_history.py scripts/audit_native_history.py "$n/DESIGN.md"
git add scripts/run_native_history.py scripts/audit_native_history.py "$n/DESIGN.md"
git commit -m 'Include the separate precision follow-up'
for step in split prepare apply
do
  python -I scripts/run_native_history.py "$step" --model "$model"
  git add "$n"
  git commit -m "Replicate precision $step"
done
python -I scripts/audit_native_history.py --out work/recomputed-precision
```

The guard on the first compact replay denies #19's local archive. Native preparation and replay run in separate guarded workers. One can open only its A/B partition of the split factors and the other only its B/C partition. Both have the public worker and calibration resources. These restrictions guard against accidental reads. This is not a claim that the histories were secret or that a later memo can be safely disclosed.
