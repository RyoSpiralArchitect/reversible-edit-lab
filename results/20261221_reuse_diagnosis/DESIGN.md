# Why cached B paraphrases fail

Exploratory diagnosis on the already public #18 bank, after its negative overall decision. No selection, new eligibility claim or change to the original experiment. Use the same 12 synthetic triples, editors and restored GPT-2 checkpoint. Stop each intervention **before C**. Separate the existing after-C losses by whether the two pre-C states already differed, both missed or both passed. The previous observations suggest a smaller pre-protection margin for B learned in the presence of A, with comparable decreases under protection for both paths.

## Counterfactuals

Use #15's exact cached B and independently recomputed B. Reconstruct the historical A with #15's CPU procedure once for each case and editor, requiring its original full-model hash. A is diagnostic input for testing the dependence of B on its training state. No new B or C optimization. In each edited layer write a rank-one outer product u vᵀ. Use the stored key for the unprotected condition and the registered #18 transformed key for the protected condition. For each of these two settings evaluate:

* ss, fs, sf, ff cross the key (first letter) and value (second letter) of cached s and recomputed f. These include the unchanged references. Use the archived editor factorization and record its scale.
* direction uses the recomputed output direction at cached norm. radius uses cached direction at recomputed norm. Both keep the cached key.
* orthogonal removes the component of the cached output parallel to the historical A output. placebo removes a projection on the same vector with coordinates rolled by half its length. Both keep the cached key and do not restore the removed norm.
* transport adds the original A response at the clean B subject into the B output, scaled to that key's subject response. This attempts to reinstate context just on B. full_A reinstalls all of A before the same B update. Count old A on the #18 wording separately, even in this positive context control.

The working hypothesis is that swapping the output direction restores more B paraphrases than swapping either key or norm, and that B suffers when it loses the original A context. If projecting out the A output or restoring its local action is sufficient, it should rescue the loss without consulting a recomputed B. An improvement with full_A alone would suggest wider context dependence. Report unfavorable contrasts too. Historical A and its output are unavailable to retrospective users who retained only B.

## Readout

Use the archived direct B, three B paraphrases and the A prompt in one greedy six-token batch. Match B labels and continuations against #18 at both endpoints before interpreting the swaps. Keep IDs, decoded text and margins against the best non-target first token. Never substitute first-token success for the whole-word criterion. Compare raw and protected actual FP32 updates on clean B and paraphrase subject rows. These are frozen-input diagnostics, not the realized multi-layer effect. Distinguish shared losses of logit margin from crossings of the answer boundary. Distinguish paired changes after C using #18 alone.

Record full results and keep any failed attempts. No choice from the hybrids is a one-pass success. A separate prospective experiment must lock an implementable write before exposing new questions.
