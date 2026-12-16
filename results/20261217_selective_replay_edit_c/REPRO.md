# Reversible Edit Lab: selective rollback → edit C

Run on the Mac CPU, FP32, without a model API. This is an exploratory extension of the lab's six fixed A/B examples, not an estimate of generalization. Both synthetic C requests are independently applied to each of the same six A/B examples. The repeated examples and two editors are not independent samples.

## Read / verify

```bash
python3 -I scripts/audit_edit_c_pilot.py results/20261217_selective_replay_edit_c/results.json
```

This rechecks the pairing and recomputes margin changes from the saved scores without a model. The optional second argument is the original repository's `results/20261110_selective_replay_rerun/results.json`, for a comparison on the 12 original probes.

## Rerun

1. Check out Reversible Edit Lab at the base commit shown in `run.json` and put `edit_c_pilot.py` in its `scripts/` directory. Use the recorded Python package versions (Python 3.12.6 on the Mac; also see `requirements.lock`).
2. Check out kmeng01/memit at `80426fd9316cf9a50c5ba15e0912f2c2c5bfe84b`, and run the lab's `scripts/prepare_factual_upstream.py` with the clean checkout and a fresh destination. The script verifies that the compatibility copy and the GPT-2 snapshot files match the lab's pinned hashes. See `run.json` for the exact inputs.
3. Run from the lab root with an unused output directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -I scripts/edit_c_pilot.py --model-dir /path/to/pinned-gpt2 \
  --upstream /path/to/compatibility-copy --out /new/output
```

The before/after margin compares B's synthetic target with its fixed real-world alternative. It does not compare B to every other vocabulary token: read the actual greedy word-prefix and text too. No-C controls verify the repeated evaluation of an unchanged branch. Both branches optimize C anew using the same request, editor, settings and frozen covariance; this is not a fixed C tensor perturbation. Control generation and KL compare each branch with itself before C.

Payload: run manifest, protocol, compact scores and outputs, optimizer logs, runner and audit. No model weights, personal files, or credentials.

The committed pilot runner is `scripts/edit_c_pilot.py`. The source commit in the manifest identifies the unchanged lab base before the runner was added. The pilot run recorded scores and short generations only, not weights.
