# Reversible Edit Lab: selective rollback → edit C

Run on the Mac CPU, FP32, without a model API. This is an exploratory extension of the lab's six fixed A/B examples, not an estimate of generalization. Both synthetic C requests are independently applied to each of the same six A/B examples. The repeated examples and two editors are not independent samples.

## Read / verify

```bash
python3 -I scripts/audit_edit_c_pilot.py results/20261217_selective_replay_edit_c/results.json
```

This rechecks the pairing and recomputes margin changes from the saved scores without a model. The optional second argument is the original repository's `results/20261110_selective_replay_rerun/results.json`, for a comparison on the 12 original probes.

## Rerun

1. For the original pilot use commit `04eb85aa6c2a6c5ebfe051cd2ec619d6b449de57`. Its `scripts/edit_c_pilot.py` matches the SHA-256 in `run.json`. The manifest's `source_commit` identifies the base before adding that script. For the follow-up and refinement use the runner files from `cc1a7d6a840cb84b3ce8c809eba4d7fe87a22fcf`. The pilot callback in that revision has the checksum in `followup-run.json`.
2. From the corresponding lab checkout, in a clean Python 3.12.6 environment on the Mac, install the locked dependencies and the local package. The isolated interpreter needs the package installed even when launched from the repository root.

```bash
python -m pip install -r results/20261217_selective_replay_edit_c/requirements.lock
python -m pip install --no-deps -e .
python -I -c "import reversible_edit"
```

3. Use a clean checkout of kmeng01/memit at `80426fd9316cf9a50c5ba15e0912f2c2c5bfe84b` and the GPT-2 snapshot pinned in `run.json`. The preparation script verifies the upstream checkout and creates a fresh compatibility copy. The pilot checks the resulting files and the model files against the pinned hashes. Use fresh output paths.

```bash
python -I scripts/prepare_factual_upstream.py /path/to/clean-memit /path/to/compatibility-copy
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -I scripts/edit_c_pilot.py --model-dir /path/to/pinned-gpt2 \
  --upstream /path/to/compatibility-copy --out /new/output
```

The before/after margin compares B's synthetic target with its fixed real-world alternative. It does not compare B to every other vocabulary token: read the actual greedy word-prefix and text too. No-C controls verify the repeated evaluation of an unchanged branch. Both branches optimize C anew using the same request, editor, settings and frozen covariance; this is not a fixed C tensor perturbation. Control generation and KL compare each branch with itself before C.

The repository includes the run manifest, protocol, scores, short generations, runner and audit. The runner writes optimizer logs locally. Those logs and model weights are absent from this archive.
