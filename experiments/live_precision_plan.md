# Same-GPU live edit, rollback and next-edit pilot

Frozen before panel execution on December 2, 2026 (Japan time). Run all three
existing novel_information_panel.json associations in file order for GPT-2,
ROME and MEMIT, each with FP32 and BF16 storage and forward on the Apple M4
GPU. The shared CUDA node is occupied. This is a same-device precision
comparison. The CPU FP32 run on these known cases is historical context.
Maintain the same panel and thresholds through any engineering repairs.
Retain first errors and all completed or failed cases.

Use pinned model and author code from the factual pilot, its frozen covariance,
contexts, hyperparameters, seed 7, eager attention and eval mode. Preserve CPU
FP64 statistical solves and FP32 latent optimizer and final update arithmetic.
Make identical arithmetic adaptations for both arms, record the source diff
and runtime, and use zstd level 3 on the exact correction. No optimizer state,
prefix cache or generation history carries over between edits. Use deterministic
operations where supported, and run an independent no-edit repeat per precision.

A is case i and B is the next case cyclically. Compare B freshly optimized from
the restored model with an independently optimized B directly from the original
model at that precision. No checkpoint reload between exact undo and B.
Use a changed-layer checkpoint as positive and ordinary factor subtraction as
diagnostic controls for undo. Bind each record to the edited bits; exact records
bind predicted bits and the target digest. Reconstruct from serialized factors
and correction plus the edited model. Require complete state, first logits and
greedy token IDs to match for no-edit repeat, checkpoint undo, exact undo and
B vs direct B. Wrong edited state and wrong prediction must be rejected. Report
any failure and its case without substituting another case.

Evaluate all 3 rewrites, 3 paraphrases and the historical 12 unrelated controls
on each state. Use a fixed left-padded batch with explicit token positions,
identical across states, at most 8 deterministic greedy tokens. Success requires
both token-prefix and complete decoded phrase at a word boundary. Report initial
absence, A success, paraphrase, other-project leakage (2 sibling rewrites),
retention of initially correct controls, and restoration to the initial answer.
Do not equate these controls with general intelligence. Report all outputs.

Proposal's qualitative advance rule is operationalized here before execution:
per algorithm/precision all 3 exact rollback and next-B comparisons and all
procedural checks pass, all 3 targets absent initially, at least 2/3 direct
rewrites and 1/3 paraphrases succeed, no sibling leaks, and every initially
correct control remains correct in every edited state (require a nonempty
baseline set). Assess all 12 cells before evaluating eligibility. Gate the
BF16 continuation on that precision's own results, with the FP32 arm for
attribution. If a method qualifies, test a two-process CPU failure/retry
fixture on saved actual data before a scale-up. If none qualify at BF16,
report first failure categories including any shared FP32 editing failure.
Thresholds are pilot decisions, not population estimates.
