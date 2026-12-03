# Live GPT-2 factual editing on Apple M4 GPU

Each method/precision arm uses the same three assigned phrases, with 12 unrelated controls and two sibling rewrites per edit. Greedy phrase retrieval requires both a token prefix and a complete word boundary.

| Precision | Editor | A measured | A absent before | A retrieved | Paraphrase | Sibling leaks | Retained baseline-correct controls | Failed gates |
|---|---|---:|---:|---:|---:|---:|---:|---|
| float32 | rome | 3/3 | 3/3 | 2/3 | 1/3 | 0/6 | 12/12 | all passed |
| float32 | memit | 3/3 | 3/3 | 1/3 | 2/3 | 2/6 | 12/12 | rewrite, no_leaks |
| bfloat16 | rome | 3/3 | 3/3 | 2/3 | 1/3 | 0/6 | 9/9 | all passed |
| bfloat16 | memit | 3/3 | 3/3 | 2/3 | 2/3 | 2/6 | 9/9 | no_leaks |

Each entry gives matches / mismatches / unmeasured out of 12 planned cells. The validated B comparison also requires a changed state and agreement with the separately optimized A for that same request.

| Comparison | Full model state | First logits | All 18 generations |
|---|---:|---:|---:|
| Checkpoint vs baseline | 12 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 |
| Ordinary subtraction vs baseline | 0 / 12 / 0 | 0 / 12 / 0 | 6 / 6 / 0 |
| Exact correction vs baseline | 12 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 |
| Following B vs direct B (pair only) | 12 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 |
| Direct B vs independent cyclic A | 12 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 |
| Changed B matching direct B and independent cyclic A | 12 / 0 / 0 | 12 / 0 / 0 | 12 / 0 / 0 |

The offline audit decoded every saved generated token sequence with the pinned tokenizer and replayed 24 layer records against the corresponding original safetensors weights. The audit recomputed both the stored write and subtract predictor from the serialized factors. Full-model and first-logit comparisons use the digests saved by the live forward pass. The frozen [plan](../../experiments/live_precision_plan.md) defines the thresholds. Each precision has three cases per editor. The repeated control questions measure retention within this panel.
