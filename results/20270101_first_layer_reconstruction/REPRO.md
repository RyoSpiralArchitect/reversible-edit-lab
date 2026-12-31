# Recheck the first-layer comparisons

## Public files

At the release revision, use Python 3.10+ and NumPy from the repository root.
Run the history check only with complete Git history.

```sh
set -eu
d=results/20270101_first_layer_reconstruction
(cd "$d" && shasum -a 256 -c SHA256SUMS)
python -I scripts/score_first_reconstruction.py
python -I scripts/score_first_reconstruction.py --git-history
python -I scripts/inspect_response_precision.py
python -I -m unittest discover -s tests -p 'test_first*.py'
```

The scorer reconstructs [the requests](requests.json) from [the first panel](../20261221_single_pass/manifest.json),
[the earlier compact applications](../20270101_history_precision/apply.jsonl) and the paired-history
[registration](../20270101_history_twins/registration.json) and [compact applications](../20270101_history_twins/compact.jsonl).
It checks the input order, shared activation digests, original factor references, paired-city column
digests from [the prior contrast](../20270101_history_twins/analysis/first_layer.csv), scalar constraints, counts,
group denominators and outcomes. History mode also checks the estimator, metric and design were committed
together, followed by the estimates and then the original comparison. This is a local ordering check,
not external registration. The second, post-hoc precision control binds its native arm to the estimate
column digest and the original numeric and bitwise layer comparison.

The optional figure uses Matplotlib and the two public JSON files. Use a new destination.

```sh
python -I scripts/plot_first_reconstruction.py --out work/recomputed-first/reconstruction.png
```

## Original-environment verification

The public file checks do not recalculate activations, vector errors, inner products, archive
hashes for withheld files or updated weights. The local verification below requires the original
B/C factors, compact sums, A/B factors and written comparison factors from the
[earlier run](../20270101_local_history/REPRO.md) and [paired run](../20270101_history_twins/REPRO.md),
the recorded local estimates and the pinned GPT-2 files. Those arrays are deliberately excluded.
For local verification in that environment, set `model` to the local GPT-2 directory. Use the same
software versions as [the estimate manifest](requests.json). The original #19 OS version differs
from the two more recent compact archives. The estimate uses the latter runtime.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
python -I scripts/score_first_reconstruction.py --git-history --model "$model"
python -I scripts/inspect_response_precision.py --model "$model"
```

The two commands above operate on local arrays, with no forward pass. The first uses NumPy
to verify 80 earlier estimates, their original A and B columns, the sum, the archived B-only
control column and the original A-only FP32 installation at the first layer. Error in the ideal
matrix compares FP64 outer products of source-precision columns before the cast and addition.
The local error compares the uncast subtraction to A's original local output. `same_state`
compares bytes. Numeric differences do not count differences of zero sign. The geometric bound
applies only to approximations with the retained B input direction. The second command uses
the CPU Torch matrix product and addition to check the native FP32 layers again, and changes only
the precision of the sum in the supplemental comparison. The FP64 ROME sum requires the original
A factor. Neither the alternate sum nor A is passed into the locked estimator.

## Repeating only the clean input pass

This is optional. For a repeat in the original environment, start in a **fresh** clean checkout of
the design revision `c03dda8c7b2c40126fb0b8990729ade6210accd5`, with `requests.json` already committed.
Use the same [local model and upstream pins](../20261221_single_pass/REPRO.md) and runtime.
Provide the local `addition` and `compile` archives for the paired histories and the
`BC` and `vectors` archives for the earlier precision trial in their original relative locations.
Use the environment variables above and a fresh output directory (absent before running).

```sh
python -I scripts/reconstruct_first.py estimate --model "$model"
```

The program starts a macOS restricted subprocess. It checks access denials at the 16 paths in
`restricted()`, including the original A factors and fit logs for both panels, comparison outputs
and prior evaluation records. It reads two B columns and the first stored response from the
retained archives. Full B/C file digests cover C as well. This protects the computation against
accidental reads at named paths. It is not a security guarantee, a blind operator or evidence
against side channels. File paths alone do not authenticate the measurement.

The model runs exactly once for each of the 32 distinct B prompts, in the same fixed layout as
the original B-only preparation. Inputs to the two candidate first projections are captured in
the same pass. They are shared across histories at the same prompt and layer. No fit, logits
or generation enter the estimate. The two A and B factors in an earlier history need not have
the same subject. The algorithm always uses the same formula.

Compare `estimates.jsonl` to the release version, including every activation and column digest.
Preserve any disagreement or partial result. Do not copy new values into the published record.
The original [estimate commit](https://github.com/RyoSpiralArchitect/reversible-edit-lab/commit/11987432c0b97de09aa8498d2542054af6a247a2)
predates the first measurement against A. The subsequent [comparison](https://github.com/RyoSpiralArchitect/reversible-edit-lab/commit/eca021bc45adbb8839d6b42ee44b006a3d950ff0)
was written with `score_first_reconstruction.py --record --model "$model"`.
The supplemental response-storage check was added after that comparison.
