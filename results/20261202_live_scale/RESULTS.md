# GPT-2 XL live ROME comparison

The two precision arms use the same layer-17 ROME setup, calibration matrix and three cyclic case pairs. Each edit receives 18 greedy probes on Apple M4.

| Precision | Initial absence | A rewrite | Paraphrase | Sibling leaks | Retained known controls | Failed gates |
|---|---:|---:|---:|---:|---:|---|
| float32 | 3/3 | 3/3 | 0/3 | 0/6 | 27/27 | paraphrase |
| bfloat16 | 3/3 | 3/3 | 0/3 | 0/6 | 27/27 | paraphrase |

| Comparison | Full state SHA matches | First-logit SHA matches | All 18 generations match |
|---|---:|---:|---:|
| checkpoint | 6/6 | 6/6 | 6/6 |
| subtract | 0/6 | 0/6 | 6/6 |
| exact | 6/6 | 6/6 | 6/6 |
| next_B | 6/6 | 6/6 | 6/6 |

| Precision | Median whole cell (s) | Max process RSS (GiB) | Median record (MiB) |
|---|---:|---:|---:|
| float32 | 85.3 | 1.62 | 0.959 |
| bfloat16 | 58.9 | 6.23 | 0.636 |

The audit rederived 6 writes and their subtraction predictors from the pinned safetensors weights and the serialized factors. Every audited correction reproduced the original stored bits. Full-model and first-logit comparisons use recorded live-run digests. Whole-cell time includes editing, inference, state hashing and file I/O. Peak RSS is the cumulative per-process high water mark. The control denominator counts initially correct answers across three edits.

The [frozen scale plan](../../experiments/live_scale_plan.md) defines the six planned cells.
