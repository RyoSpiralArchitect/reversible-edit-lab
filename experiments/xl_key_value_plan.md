# GPT-2 XL split-context ROME experiment

Frozen before the new model measurements. Use the GPT-2 XL weights, layer 17,
three synthetic associations, calibration, covariance, seed 7, MPS runtime,
three fixed context prefixes, optimizer settings and storage dtypes of PR #9
(revision b03e30f060c83958204d7ef481b8178254ff904c). The canonical and crossed
diagonal results and original six forms have already been seen. Compare FP32
and BF16 separately. Run BF16 first. Use the same three cases in their original
order in every cell and keep all outcomes. There is no fresh-entity test here.

Cross two context choices independently. Each component sees either the
canonical form in all three rows or the original three crossed rows (canonical,
noun change, frame change). The prefixes and their order are fixed for both.
Arms, in run order, are canonical-canonical, crossed-canonical, canonical-crossed,
crossed-crossed, where the first label applies to the key calculation and the
second to latent target optimization. Keep the canonical first row for target
initialization and the canonical request for the readout and normalization.
Compute the final right vector with the actual key selected for that edit.
Run every direct and post-undo edit afresh from model activations. No factor
splicing. Only the verified covariance and its inverse may be reused.

Primary endpoint: greedy completion begins with the full correct phrase at a
word boundary on the held-out joint question. Report the three paired
per-case outcomes. An arm recovers all three when it reaches 3/3; a smaller
count is partial. A change to one component suffices on this panel if its
single-change arm recovers 3/3 and both experimental controls reproduce.
If only the joint change recovers all three, interpret single-component partial
effects separately. Secondary signals are teacher-forced target-token ranks,
total target log probability and decoded free generation. Use the same 8-token
greedy horizon as PR #9. Report key, value and interaction contrasts on matched
cases descriptively, without significance tests or retuning.

Add two held-out wordings: “The access code for X is” and “For X, the access
phrase is”. With the existing canonical and “For X, the access code is”
conditions these cross wording and construction. Treat fronting as a change
in construction, including word order, capitalization, punctuation and the
preceding context of the subject. Interpret token scores within each fixed
batch. The original six forms retain their original batch, the two additions
use a separate fixed batch. Keep the original 18-question panel as well.
The joint, far1, far2 and both new forms are excluded from both optimizations.

Each of 2 precisions × 4 arms × 3 cases yields one A → undo → independently
optimized next B chain. Positive reference endpoints are the archived diagonal
full states and both prior measurement panels. Check the unedited repeat first.
Require strict equality of full state, first-step logits of all panels, and all
greedy token sequences after undo and against a state-changing independent
direct B from the next case (cyclic). Check the edited-layer and prediction
digests and the exact correction, plus rejection of wrong source and predictor.
Keep local specificity visible: edited target phrases emitted for either wrong
project on every form, and retention of initially correct unrelated controls.
Qualify a full transfer with the original query retained in all cases, complete
restoration/chaining, and no new primary-form sibling leaks or lost known
controls. Report raw behavior even when a qualification fails.
