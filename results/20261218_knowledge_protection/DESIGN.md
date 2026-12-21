# Does protecting calibration inputs preserve answers to other questions?

Single prospective comparison on the [B protection](../20261218_guard_b/README.ja.md) states. This reuses the 12 known synthetic edit triples, two editors and two B paths. All 48 arms are paired. Only the evaluation panel is new. No inference treating the arms, repeated questions or paraphrases as independent. Earlier decisions remain frozen.

## Inputs and writes

Keep the previous checkpoint, seeds, editor factors, layer order, arithmetic, direct questions, prefix rule and six greedy tokens or EOS. The baseline must reproduce all 48 prior B-guard hashes. Use all real token positions from the 12 near and 12 far controls of the public #16 bank. Capture the edited projection inputs once at the **unedited** GPT-2 checkpoint in a shared calibration batch. Normalize each non-padding row to unit length. No calibration answers, generated continuations or evaluation questions enter the update. The per-arm forward and input/output factor conventions are unchanged from #16.

For each layer keep B protected at every direct position and restore the response of the original C update at C's last subject token. Given these linear constraints and original key u, the primary method **mixed** chooses v minimizing

    ||v - u||² + 8 ||A v||²

where A contains both groups of calibration rows. Fix 8 before measurement to penalize unit directions more strongly than Euclidean distance while allowing residuals. Use the #16 nearest feasible key g and project A into the null space of the exact constraints, giving Z. The answer is g − Zᵀ (Z Zᵀ + I/8)⁻¹ A g. Use FP64 linear algebra and the original editor's precision for the rank-one product. Add in FP32.

| Fixed method | Calibration treatment |
|---|---|
| guard | Exact #16 reference, no additional penalty |
| mixed | Both groups, primary |
| near | Only geography and language |
| far | Only general knowledge |
| hard | Both groups as exact constraints on base activations |
| shuffled | Permute all columns of A together with NumPy default_rng(173) before the same mixed solve |

Freeze the design and code, then register a digest of the complete bank with its answers and renderer. Commit all 288 states with file access to the private bank denied. Measure once on the same fresh panel for every method. No new dose, model fit, parameter choice, outcome-based exclusion, retry after exposure, per-case winner or adoption change. A partial run stays incomplete.

## Scoring and decision

For each arm generate on clean GPT-2, on its own pre-C state twice for identity, and on every locked write. Score a fresh 33-prompt panel using the #13 diagnostic and the #16 B-intrusion definition. Retire prior prompt families through #16. The 12 new near subjects and 12 far questions have explicit, case-sensitive acceptable leading answers with the existing whole-word prefix rule. No post-run aliases. Some alternatives and correct free-form answers may be missed. Also report log probability mass on distinct accepted first tokens, which cannot validate a whole answer.

* For each near and far group separately freeze eligibility at **pre-C correct**. Count retained answers, lost answers, and previously incorrect answers gained. Tabulate paired wins and losses relative to guard within the very same eligible arm/question pairs. Also show the subset already correct on clean GPT-2 and pre-C, distinct question coverage, and per-question counts. No claim for an empty denominator. A changed continuation is not automatically a lost answer.
* Call the primary factual retention criterion met only with nonempty eligible sets in both groups, no fewer retained in either and strictly more in at least one versus guard. Report shuffled, single-group and hard controls separately. Require more total eligible answers retained than shuffled for a specificity claim.
* Require at least guard's C direct and joint counts, retention of all 42 pre-correct direct B answers, zero direct B→C substitutions, no decrease in either paraphrase hit count versus guard, and no new old-A presence for the edit criterion.
* Require no more changed continuations in each of near and far, strictly fewer in one or both, and more diagnostic-v1 passes than guard for the locality criterion. Report geography/language/far median KL(pre || post) and every blocker. Report all three criteria independently. Overall support needs all three. Withhold verdicts on direct reference drift. Exploratory interventions cannot replace mixed.

Question authoring precedes the seal. The author sees questions at design time. A sealed local directory separates the write process from the evaluation panel. It cannot certify semantic independence or prevent history rewriting by an operator.
