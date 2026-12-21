# Protect B when writing C

Prospective intervention on the 12 already exposed synthetic triples of [the prior holdout](../20261218_edit_c_holdout/README.ja.md). The old audit observed 42 correct direct B prefixes before C. Native C lost 33 of them, including 28 that then began with C's target. This is a mechanism test on those same edits. The only fresh data are the wording and control panel. Keep all earlier receipts, policies and decisions frozen.

## Freeze before reading outcomes

Use all 12 triples in manifest order × ROME and MEMIT × stale and fresh B (48 arms, clustered by triple). Start every arm from its exact pre-C state. Reuse its original fitted rank-one C factors per layer. Keep GPT-2, seed 7, editor layers, right padding, FP32 MPS eager inference and six greedy tokens or EOS pinned as before. No added B, parameter sweep, best-of selection, exclusions, retry after observing outcomes or changes to the earlier adoption decision. Commit the code and design, then the registration with factor hashes and new probe digest. With the new probe vault unreadable, commit all 336 post-write state hashes. Open the bank once for measurement. Incomplete runs are incomplete evidence.

## Intervention

The GPT-2 Conv1D update at a layer is u vᵀ (3072 × 768). Take **one** pre-C forward per arm on a batch of three direct prompts. Obtain the input rows of the edited projection at every real B position (matrix X), the last subject position of C (column x), and all real positions of another B prompt. Neither labels nor generated continuations enter this computation. P projects onto the null space of X using FP64 SVD with relative cutoff 1e-10. Set f = Pu, z = Px and s = xᵀu. Reject degenerate spans. Always keep v fixed. Cast the modified u to the editor's original precision before forming the update and adding it in FP32.

| Method | Input vector | Purpose |
|---|---|---|
| native | u | Unmodified C, gain 1 |
| half | u / 2 | Simple attenuation |
| null_b | f | Remove B without restoring C signal |
| **guard** | f + z (s − xᵀf) / (zᵀz) | Primary. Closest vector to u satisfying Xu′ = 0 and xᵀu′ = s |
| decoy | guard with X from next triple cyclically | Same B template with a different subject |
| minimum | z s / (zᵀz) | Secondary. Least-norm vector satisfying both constraints |
| norm | u scaled to guard's norm per layer | Control for update size |

Log each layer's actual FP32 change relative to native (Frobenius norm ratio, relative B response, relative C response error at fixed inputs). A zero response throughout the B prefix predicts first-step preservation in exact arithmetic. Later generated tokens have new inputs. For MEMIT the earlier C writes can change the later C activations. Matching at fixed inputs does not guarantee success. One write per method here assumes precomputed C factors, with one additional forward to capture the inputs. The editor fit itself remains iterative.

## Readout

Use the original development bank and a second bank with the identical direct prompts and 31 new probes per case. Check the latter against exposed history through the prior compiler. Measure all methods on both panels, comparing to each panel's own no-C reference (repeated for exact identity). Compare development no-C/native/half IDs and corresponding state hashes with the original. Report mismatches and withhold the primary conclusion on reference drift. Use whole-word target prefixes, including for intrusion. One-token target probabilities and best-competitor margins at step one are diagnostics. A correct token followed by a word fragment may fail the prefix check.

* Primary cohort is the fixed 28 pre-correct B → native C intrusions. Report simultaneous B and C direct success after intervention, persistent C intrusions and other failures. Also count new intrusions, all joint successes, B retained / 42, C / 48, and paired gains and losses against native, half and decoy. Evaluate the direct endpoint on the development bank. Check direct replication on the new bank separately.
* Call the direct mechanism supported only if guard recovers at least one of the 28, beats native, half and decoy in total joint hits, introduces no new B→C substitutions and retains C in all 48 arms. Report every component even on failure. No alternative method can replace the primary.
* Separately, on fresh wordings count pre-correct B paraphrases lost to C, recovered B, all B/C paraphrase hits out of 144 per side and all 48 diagnostic-v1 passes. Require strictly fewer pre-correct B→C intrusions with no drop in total B or C paraphrase hits versus native to claim wording transfer. Report joint direct + at least one B and C paraphrase hit, old A presence and returns, changed near and far continuations, and group median first-step KL(pre || post) in nats. Generation changes do not imply incorrect answers. Keep editor/path breakdowns and per-triple outcomes. No inference treating repeated arms or wordings as independent, no generalization to new edits or model scales, no policy promotion.
