# Follow-up: fixed-update crossover and B/C coexistence

Use the model, editor compatibility copy, and Python environment in [REPRO.md](REPRO.md). Run from the repository root:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -I scripts/edit_c_followup.py --model-dir /path/to/pinned-gpt2 \
  --upstream /path/to/compatibility-copy --out /new/output
python -I scripts/audit_edit_c_followup.py /new/output
```

For the saved run, pass this results directory to the audit. The original pilot scores remain in `results.json`, with original runner checksum in `run.json`. The follow-up runner imports the pilot with an optional callback; it records its own manifest. The model-free audit compares original and follow-up native six-token direct continuations, reconstructs the selected gains, and counts collateral changes from stored token IDs.

- **C crossover:** each optimizer produces one C delta on its own B state. Apply each of the two resulting FP32 tensors to each B state without re-optimizing it. The model states, rather than the optimizer, vary within a source column. The rounded weight change can depend on the receiving state. The original native pairing is the diagonal.
- **Dose and B feedback:** from the receiving pre-C B state, multiply its native C delta by each prescribed C gain; optionally add its own saved B delta again at the prescribed fractional gain. This is post hoc direct-probe feedback, not joint retraining, and not unconditional retention. Set weights back to the same pre-C state before trying each candidate. Require both direct answers to begin with the intended whole word, then choose the smallest `abs(1 - C gain) + B boost` with the stated tie breaks. Do not select on paraphrases or controls.
- **Scoring:** six-token greedy continuations; direct and paraphrase prefix success separately. First-step target versus the highest-scoring *other* token is distinct from the original pilot's fixed real-world alternative. Other generations are compared against each arm's own before-C generation, not an external label. The controls are six other geography prompts, six language prompts and twelve unrelated prompts; the "far" panel includes the original four. A is probed on its own direct template, with its old synthetic target, not a proof of absence under every prompt.
- **Boundaries:** same six editor/A-B fixtures and two synthetic C requests as the pilot, no independent holdout of edit cases. B paraphrases include one used in the pilot. Both gain selection and a retrospective best common gain inspect the fixed direct cases, so neither measures performance on fresh edit requests. Unrelated generation changes are not necessarily errors; no quality label was assigned.

## Exploratory finer grid

The primary grid left one reuse miss (MEMIT, conflicting A/B targets, same-relation C). The following rerun reuses the same model, prompts, and scoring, and narrows the gains only for that known miss. Keep this result separate from the primary grid. The runner also reruns the corresponding ROME optimization as part of the shared driver; the finer grid is only scored for MEMIT.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python -I scripts/edit_c_refine.py --model-dir /path/to/pinned-gpt2 \
  --upstream /path/to/compatibility-copy --out /new/refined-output
python -I scripts/audit_edit_c_followup.py /new/output --refinement /new/refined-output
```
