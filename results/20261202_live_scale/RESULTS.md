# GPT-2 XL live ROME comparison

The two precision arms use the same layer-17 ROME setup, calibration matrix and three cyclic case pairs. Each edit receives 18 greedy probes on Apple M4.

| Precision | A measured | Initial absence | A rewrite | Paraphrase | Sibling leaks | Retained known controls | Failed gates |
|---|---:|---:|---:|---:|---:|---:|---|
| float32 | 3/3 | 3/3 | 3/3 | 0/3 | 0/6 | 27/27 | paraphrase |
| bfloat16 | 3/3 | 3/3 | 3/3 | 0/3 | 0/6 | 27/27 | paraphrase |

Each entry gives matches / mismatches / unmeasured out of 6 planned cells. The validated B comparison also requires a changed state and agreement with the separately optimized A for that same request.

| Comparison | Full model state | First logits | All 18 generations |
|---|---:|---:|---:|
| Checkpoint vs baseline | 6 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 |
| Ordinary subtraction vs baseline | 0 / 6 / 0 | 0 / 6 / 0 | 6 / 0 / 0 |
| Exact correction vs baseline | 6 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 |
| Following B vs direct B (pair only) | 6 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 |
| Direct B vs independent cyclic A | 6 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 |
| Changed B matching direct B and independent cyclic A | 6 / 0 / 0 | 6 / 0 / 0 | 6 / 0 / 0 |

| Precision | Timed completed cells / planned | Median whole cell (s) | Max process RSS (GiB) | Median record (MiB) |
|---|---:|---:|---:|---:|
| float32 | 3/3 | 85.3 | 1.62 | 0.959 |
| bfloat16 | 3/3 | 58.9 | 6.23 | 0.636 |

The audit rederived 6 writes and their subtraction predictors from the pinned safetensors weights and the serialized factors. Every audited correction reproduced the original stored bits. Full-model and first-logit comparisons use recorded live-run digests. Whole-cell time includes editing, inference, state hashing and file I/O. Peak RSS is the cumulative per-process high water mark. The control denominator counts initially correct answers across three edits.

The [frozen scale plan](../../experiments/live_scale_plan.md) defines the six planned cells.
