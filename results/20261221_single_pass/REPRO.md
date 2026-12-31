# Reproduce the cached one-pass comparison

The [design](DESIGN.md) fixes the questions to answer, methods, decisions and accounting. All observed counts are descriptive on GPT-2 with synthetic edits. The [earlier diagnosis](../20261221_reuse_diagnosis/README.ja.md) includes all development conditions, including the ones that did poorly.

## File-only check

Run in the repository root with Python 3.10+ and NumPy. Use a fresh output directory. Neither the model nor Git history is required by the offline scorer.

```bash
d=results/20261221_single_pass
r=work/rechecked-one-pass
(cd "$d" && shasum -a 256 -c SHA256SUMS)
python -I scripts/tabulate_one_pass.py --out "$r"
python -I scripts/report_one_pass.py --out "$r"
for f in arms.csv edits.csv facts.csv summary.json breakdown.json failures.csv
do
  cmp "$d/analysis/$f" "$r/$f" || exit 1
done
python -I -m unittest discover -s tests -p 'test_one_pass*.py' -v
```

Use the [metadata adapter](TABULATION.md) when exporting the registered rows. The auxiliary breakdown and archive tests above are for the original release, which includes an interruption receipt. With a Japanese font and matplotlib, `python -I scripts/plot_reuse.py --prospective --out "$r/replay.png"` recreates the figure. Effects are paired by case, editor and, where applicable, exact question. `replay_vs` counts gains and losses of replay relative to the named comparator. The before/after fields in B_final and B_before contrasts count wordings. The unqualified `B_before` in the totals counts direct hits.

## Records and limits

- [Registration](manifest.json) commits all case assignments, design and source hashes, the raw-bank digest, a fingerprint of all renderings and the answer lists. [Prompts](prompts.json) and the [envelope](sealed.json) are public now. Retire this bank from subsequent transfer tests.
- [History](cache.jsonl) stores full-state hashes at A, A+B, both rollbacks and before/after each native C, plus mutable hashes and per-path factor hashes. The 24 known histories were verified against #15. For new histories, 24 × 5 native CPU fits produced A, B learned after A, C fitted on replayed raw B, independent B and its C. Native fits use the pinned stopping rule with at most 20 optimizer iterations. A restoration before this project is documented in the diagnosis. Historical fits are never counted as free.
- [Write schedule](writes.jsonl) covers every control and candidate. Mutable-state hashes cover the three GPT-2 projection matrices in transformer layer order, with all other weights fixed by the model pin. Each effective FP32 residual is normalized by the norm of the requested output vector after converting to factor precision. The other-position error is a Frobenius norm. Inputs in the forward pass are intervention-specific. These are local input-response checks, separate from model outcomes.
- The [independent replay](isolated.jsonl) used a fresh worker with no access to the comparison factors, locked deltas, readout, new question bank or #18 readout. It checked the denial on specific paths and measured the batch shape. It compared its CPU state hashes, counters and residuals with the commitments outside the sandbox. This is a second reproduction of the same deterministic rule, with no scoring. The B-only diagnostic weight is assembled without a model query. Restoring the fixed base before starting a new arm is outside the installation count.
- [Readout](observations.jsonl) retains all 57 decoded texts and ID sequences per state. It records the B/C first-token log probabilities and winning margins, accepted first-token masses on controls, and first-step KL in nats. The gold lists can contain multiple tokens. First-token diagnostics do not replace the leading whole-word criterion. The model-free program rechecks labels and counts from the archive and validates per-prompt KL coverage. It cannot reconstruct the original full logits.
- [Scores](analysis/arms.csv) include clean-reference fields prefixed with `chain_` and incremental fields measured against the matching B state. The original diagnostic-v1 uses the primary 33 prompts only. [Edit rows](analysis/edits.csv) cover the nine edit probes, including old A. Its margin is blank because it was not measured. [Factual rows](analysis/facts.csv) include all 48 controls. Continuous retention requires clean, B-only and final hits. The primary and supplementary sets are pooled only for the full-panel comparisons in the design. A changed continuation can still have the same accepted prefix.
- [Totals](analysis/summary.json) include both panels, editor splits and paired transition counts. Each count of near/far eligibility repeats the same distinct questions over the corresponding editor and case arms. [Additional splits](analysis/breakdown.json) show A/B relationships, first-token vs word boundaries and per-control support. [Exception rows](analysis/failures.csv) include all primary replay arms with an incomplete edit set or a failed diagnostic. No arm is replaced.

### Audit trail

- `2f6a54d` fixed the design, scorer and runner before `ef5a796` registered the bank and 24 triples.
- The host app updated during cache preparation. The [interruption record](cache.interrupted.json) binds the first 14 rows and next arm. All 28 known factor files matched. No novel fit had started. The [recovery program](../../scripts/resume_one_pass_cache.py) called the unchanged cache builder only for the remaining 34 arms, in order, and appended the rows without rewriting the prefix. [The completion receipt](cache.finished.json) also commits the suffix. This recovery is specific to the original interruption. Do not reproduce an interruption in a clean run.
- `a1125c0` committed the histories. `f0f02c0` committed all mutable-state hashes and isolated verification before the evaluator could read the bank. Verify the registration, cache and write parent links in full Git history. Local timestamps and hashes establish the recorded sequence but cannot authenticate an operator.

### Additional factor diagnostics after readout

These are descriptive follow-ups outside the registered policy. To recreate them from the original **local** archives run the following in the same shell after the file-only check.

```bash
python -I scripts/audit_one_pass_factors.py --out "$r"
cmp "$d/analysis/factors.csv" "$r/factors.csv"
cmp "$d/analysis/native_c.csv" "$r/native_c.csv"
```

[Layer comparisons](analysis/factors.csv) cover 96 arm-layer pairs, two roles and both input (u) and output (v) columns. Each comparison gives exact numerical equality, signed cosine and left/right norm ratio in the stored convention. The native comparison uses the unmodified editor columns. The three other comparisons use the new columns prepared for installation. The direct subject constraint fixes the scale of these new columns. A v column for C includes the requested B+C response at that subject. No layer-wise statistic is a new selection criterion.

[Native C fitting records](analysis/native_c.csv) give the final logged loss, average target probability and number of logged objectives for the 48 new C fits. These are native training objectives, distinct from downstream greedy generation. The original arrays were checked against their prereadout hashes. Fit text logs were first hashed in this post-readout analysis. No missing historical logs were imputed. Neither raw factors nor local fit logs are part of the release.

## Model replay

Use the [diagnostic environment](../20261221_reuse_diagnosis/REPRO.md) and its verified A reconstruction, the original #15 factor cache, the original #18 factors, and the same pinned CPU upstream, Apple M4, MPS FP32 and software versions in the manifest. The model and local factors are not distributed. Use a **separate full-history working copy** on a new branch at `2f6a54d`. Set `release` to the commit containing these instructions. Install the verification scripts and the export adapter before registering. These tools are outside the writer. New runs will have different times and commit IDs. Never replace the archival outputs.

```bash
d=results/20261221_single_pass
p=work/20261221_single_pass
model=/path/to/pinned-gpt2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
git restore --source=f0f02c0 -- scripts/check_one_pass_local.py scripts/verify_one_pass_isolated.py
git restore --source="$release" -- scripts/tabulate_one_pass.py
git add scripts/check_one_pass_local.py scripts/verify_one_pass_isolated.py scripts/tabulate_one_pass.py
git commit -m 'Include the offline export adapter and independent checks'
mkdir -p "$p/vault"
git show "$release:$d/prompts.json" > "$p/vault/prompts.json"
python -I scripts/run_one_pass.py register --model "$model"
git add "$d/manifest.json"
git commit -m 'Register the replicated study'
python -I scripts/run_one_pass.py cache --model "$model"
git add "$d"/cache.*
git commit -m 'Record the immutable histories'
python -I scripts/run_one_pass.py write --model "$model"
python -I scripts/check_one_pass_local.py --model "$model" --before-evaluation
python -I scripts/verify_one_pass_isolated.py --model "$model" --out "$d/isolated.jsonl"
git add "$d"/write.* "$d/writes.jsonl" "$d/isolated.jsonl"
git commit -m 'Lock B and BC before reading the bank'
python -I scripts/run_one_pass.py evaluate --model "$model"
cp "$p/vault/prompts.json" "$d/prompts.json"
python -I scripts/check_one_pass_local.py --model "$model"
python -I scripts/tabulate_one_pass.py --out work/replicated-scores
```

These commands assume macOS file access controls. The isolated check needs the original bank location under the ignored work directory. All inputs to the primary candidate are registered edit requests, its own A/B/C factors, public background prompts, and the restored GPT-2 weights. For a replication using only the already prepared histories, replay the pre-existing working copy in isolation instead of rerunning the fits. Use a new destination for the verifier. Compare its JSONL output to `isolated.jsonl`. A changed environment or missed equality is a separate observation. Do not retune on the bank.
