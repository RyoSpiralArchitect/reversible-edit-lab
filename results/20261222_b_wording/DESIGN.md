# Which words in the map question predict failure?

This is a fixed-state diagnostic motivated by the nine exposed B misses in the [registered readout](../20261221_single_pass/README.ja.md). It cannot rescue a miss or change any earlier verdict. Only the prompt is varied. No new edit, fitting, parameter choice, evaluation bank for selection or adaptive follow-up. Retire every new rendering as a development prompt.

## One run on all arms

Use the 48 existing case-editor pairs, both B-only and BC, on every primary method (guard, without_a, replay, fresh), plus the matching clean model. Require the previous full archive checksums, model pins and mutable-state hashes. Use GPT-2, MPS FP32, six greedy tokens or EOS and the same whole-word predicate. At each of these 432 evaluations present one fixed batch of 11 prompts. Include the direct B question, the other two successful B wordings and all eight crossings below. The first crossing reproduces B_para0. Compare all four repeated questions to archived token IDs, including the clean references. Report drift and withhold the mechanistic comparison if any repeated IDs differ. No reruns to resolve a model outcome.

Cross three binary factors in the order shown. Use the identical B subject string at the same token span in every pair. Verify with the tokenizer, including equality of the full causal prefix up to the subject within each framing, and equality of all tokens before the extension.

1. Frame before the subject. `On a map of {}` versus `In a guide to {}`.
2. Marker after the subject. `, the star marking the capital points to` versus `, the symbol marking the capital points to`.
3. Ending. Stop there versus append ` the city of`. The latter explicitly cues the response type and changes the answer position. It is a probe of conditional access, not an unassisted recovery or an equivalent test item.

## Predictions and reporting

My leading prediction is that competition from a direction such as “the north” at the bare ending explains more of the failure than the frame or marker alone. On final replay, expect the city cue alone to yield a larger paired net gain over map/star/bare than either swapping map for guide alone or star for symbol alone. Require a positive net gain and strict superiority over both. Also expect the median paired target margin change to be positive for the cue. Report both tests independently. If the guide frame wins instead, the subject's left context is a stronger lead for this pair of frames. A marker effect would implicate words after the subject even at a fixed answer position. The chosen pairs do not identify a universal semantic mechanism.

Publish whole-word gains and losses for each factor relative to the original and over all four matching settings of the other factors. Include the signed first-token margin, log probabilities of the B target and of “ the”, and the top competitor for each prompt. Show clean, B-only and BC by method. Separate the previously failed nine from the other 39, and give editor and panel splits. Check whether a stronger target, weaker competitor or both accompany any improvement. Count the paired difference against fresh. These are repeated measurements on the same triples. Do not select or report the best wording as a new score.
