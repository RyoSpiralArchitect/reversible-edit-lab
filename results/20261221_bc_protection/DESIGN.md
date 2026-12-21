# When to protect neighboring knowledge

Prospective 2 × 2 factorial comparison on the same 12 synthetic GPT-2 triples, ROME and MEMIT, and both B paths (48 paired arms). Targets and paths were already studied. The new questions and acceptable answers are sealed. The [previous comparison](../20261218_knowledge_protection/README.ja.md) suggested that considerable attrition precedes C. The primary prediction is that protecting both writes will improve continuous retention relative to protecting neither, with the largest benefit from intervening at B. A competing possibility is that making B less disruptive also weakens B or makes the subsequent C fit less reliable.

## Interventions fixed before measurement

The first bit toggles protection of neighboring inputs at B, the second toggles it at C. All four cells retain the #16 protection of the B direct prompt during C. No additional gain, B boost, prompt adaptation, dose search, per-arm choice or policy change.

| Cell | B | C |
|---|---|---|
| 00 | #15 replayed B | #16 guard |
| 10 | protect B write | guard on a newly fitted C |
| 01 | #15 replayed B | #17 mixed |
| 11 | protect B write | mixed on the same newly fitted C as 10 |

Each arm uses its original B factors, including the distinction between B learned after A and B recomputed independently. Start from the restored base. Reuse the public #16 controls, their base-model activations, row normalization and the #17 penalty of 8. For the protected B, at every edited layer minimize ||v − u||² + 8 ||A v||² for original key u, calibration matrix A and new input key v. Preserve the scalar response at the last B subject token of the restored base. Keep the output vector fixed. There is no earlier active A to protect. At C the two equalities from #16 still apply.

Reuse the exact #15 C fit on original B. On each protected B refit C once using the identical CPU optimizer and pins, then share that fit across both C conditions. This gives 48 new C fits and 192 final states. B contrasts at the end of the chain include adaptation of C to the new B. The before-C readout isolates the earlier step. Each C contrast holds both the incoming state and C fit fixed. All 96 original-B final hashes and 48 original-B pre-C hashes must match #17. Use the #16/17 one-batch activation capture with MPS FP32. Fit iterations are separate from the single constrained write.

Commit the design, scorer and runner before registering the complete bank digest. Deny the write process file access to the private bank. Commit all states before measurement. Score all cells in one evaluation, comparing the original B and C direct continuations with #17. Withhold verdicts on reference drift. Keep any incomplete run. Never change the bank, answers or intervention after exposure.

## Endpoints

Use 57 prompts per state. The primary 33 comprise B, C, A, six new edit paraphrases and the standard 6 geography, 6 language and 12 far controls. Another 24 controls cover US state capitals, identifying languages and general knowledge. The primary controls use new near subjects. Exclude prior question strings through #17. Record matches to #14 synthetic answer words and exclude #15 edit targets from the gold lists. Novel wording cannot establish conceptual independence. Use greedy six-token or EOS, prior leading whole-word rules and no added answer aliases. Never select probes or edits on measured performance.

* Pool the two disjoint control sets within near and far, 24 questions apiece. Freeze eligibility at **unedited correct**, common to all four cells. Count hits after B, after C, after both consecutively, lost at B, lost at C and recovered at C. Also show total hits and conditional pre-C retention. The latter is comparable only within one B setting. Report distinct eligible questions and per-question evidence. An empty eligible group has no retention verdict.
* Count paired improvements and regressions, simple B and C effects with the other bit fixed, and the difference of differences (11 − 10 − 01 + 00). Include individual B and C paraphrase transitions, direct B/C, old A, intrusion and editor/path breakdowns. Repeated arms and questions are dependent. Report descriptive counts only.
* Use the primary 33 to compute diagnostic-v1 against each arm's own pre-C reference as before. Separately apply the same thresholds to the full change from clean, labeled chain diagnostic. Report exact generation changes and first-step KL at both stages. A changed continuation need not lose its factual prefix.
* The primary comparison is 11 against 00. Require no decrease in continuous hits for either group and a strict gain in at least one. Require no decrease in pre-C B or final B, C, joint and each paraphrase count, no increase in A presence or direct B→C substitutions. Require more chain diagnostic passes with no increase in full-chain changed continuations in either pooled group. Report all three gates and their conjunction. The intermediate cells do not replace the primary intervention.

No earlier data or adoption decision changes. The bank author can see the questions during design. The digest and local file restrictions separate execution stages and do not authenticate an operator.
