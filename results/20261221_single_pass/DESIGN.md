# Does one cached replay pass recover B after A disappears?

## Scope frozen before measuring new outputs

Select just the **single** rule from the public [mechanism study](../20261221_reuse_diagnosis/DESIGN.md). It was the only one of 15 development rules to pass diagnostic-v1 on all 24 cached arms from both reference states in the exposed #18 panel. Its 68/72 B and 65/72 C paraphrases leave room for failures. No changes after the new bank is opened.

Run two separate panels. Each has 12 triples crossed with ROME and MEMIT, two triples per A/B by C relation cell. The wording panel keeps #15's synthetic triples. The novel panel uses the [fixed pool](../../experiments/one_pass_reuse.json) and #15's deterministic allocation after excluding the historical families and prior answer words. Subjects need not be single tokens. All requested answers must be one GPT-2 token with preceding space. Include every allocated arm. No replacements, abstentions, per-case policy choice or new threshold. Both panels share the new bank. The author sees questions at design time. These are descriptive checks of wording and target transfer on one GPT-2 checkpoint.

## What one pass counts

At replay the input is a restored model, an A update, a B update learned in the presence of A, and the original C update learned after replaying uncorrected B. Each update is a set of layer-wise key and value factors. #15 kept B and C. For historical A use only the reconstruction verified against the old full-state hash. For new triples run the original upstream editor offline for A and B, undo B and A exactly, then fit C on replayed B. Separately fit independent B and its C for the recomputation control. Those five offline fits per new arm must be counted. The cost of learning a previously unseen C has **not** been eliminated.

Each replay uses one batched backbone forward, zero optimizer or backward steps, zero generations and one installation of the assembled weights. No pre-C score or second model probe enters the write. Count forwards in the worker. Before installation compute both the B-only state for a later diagnostic and the combined state on the CPU. Apply the registered B and C deltas successively in FP32 to a private copy, retaining original matmul precision. Later evaluation, other control arms and the once-only preparation of the history are separate costs.

In every selected MLP layer let x and y be the last subject inputs in the two direct prompts. Let A, B and C denote the historical update matrices. Use the two output vectors x(A+B) and y(B+C). Route these with a two-column input matrix W. On both direct prompts including their supplied target token, require a unit response in the appropriate column at that subject only and zero everywhere else. Propagate these two temporary subject contributions in the same forward so subsequent layers see the intended context. Use the minimum of ‖W‖² + 128 ‖ZW‖² subject to these equalities. Z contains unit-normalized public background activations, one per distinct causal token prefix. The reused batch routine also carries six public helper sequences. The single rule takes no equality or calibration rows from those sequences. Record effective FP32 errors at the actual direct input rows. Verify that the inputs are unmodified. Keep A confined to B's response in this construction. This equation makes no semantic guarantee about other contexts or old A.

## Paired comparisons

* guard is the #18 cell 00 baseline on cached B. Use a separate capture on that B and protect B's direct question during C.
* without_a uses the same one-pass rule and cached B/C with the A contribution removed. It recomputes its own downstream activations.
* replay uses the A contribution. This is the only primary candidate.
* fresh uses the same rule with no A term and its own independent B and C factors. This control is never passed to replay.
* On the wording panel alone, also measure #18 cell 11 on each path, including its previously fitted C. Require exact pre and final hashes for all historical references. Compare the direct B/C continuations on the old references with #18. Withhold a panel verdict on reference drift.

Seal one bank of 57 probes per case in the #18 format, excluding all earlier strings and previously used primary near control templates. Measure A by its new wording, B and C by the direct prompt plus three unused paraphrases each. Use two sets of 6 geography, 6 language and 12 far controls. The additional geography prompts concern landmarks. Use predeclared answer lists, exact leading word boundaries, six greedy tokens or EOS. Compare clean, after B, and after C, checking locked weights before generation. No tuning on this bank. Preserve interruptions. Report missing support as missing.

## Decisions for each panel

1. The mechanism prediction requires more B paraphrase hits with replay than without_a both before and after C. Report paired gains and losses and margins against the strongest other first token.
2. Count the frozen diagnostic-v1 against both one's own B state and the clean model on the primary 33 probes. The strict one-pass target requires all 24 joint direct hits and all 24 passes from **both** references. Count perfect paraphrases separately. No partial pass is rounded up.
3. Separately apply #18's aggregate decision to replay against guard. Continuous retention from clean on the pooled near and far panels must increase in at least one group with no decrease in either. Pre-C B and final B, C, joint and each paraphrase count may not decrease. Old A and direct B→C substitutions may not increase. Clean-reference diagnostic passes must increase with no increase in pooled changed generations in either group. A change alone is not an error. Publish each component. Report paired results against fresh and the old protected references without substituting them for guard.

Keep all previous decisions intact. Report distinct clean-correct questions, eligible repeated observations and paired gains and losses. Neither repeated probes nor arms support independent-sample inference. Verify sources including scoring dependencies, state commitments, full token re-decoding and reference IDs. Register and commit the bank digest before new fits, commit the cache then all write hashes before exposing prompts. The sandbox guards the write stages against accidental reads. Local Git history and hashes do not authenticate the experimenter.
