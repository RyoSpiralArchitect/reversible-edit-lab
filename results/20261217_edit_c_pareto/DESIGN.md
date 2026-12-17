# Diagnostic policy v1

Scope is the 12 historical ROME/MEMIT × A/B × C cells in PR #12 and, separately, the single post hoc refinement. Both grids are read from cc1a7d6a840cb84b3ce8c809eba4d7fe87a22fcf. Each path uses its own B state, B update and native C update. Compare paths within the same cell and grid, matching gains for candidate comparisons. Compare selectors on the same cells even when their selected gains differ. Report abstentions and denominators. Keep saved and new device measurements separate. No adoption decision changes.

The direct baseline minimizes (abs(1 − C gain) + B boost, B boost, C gain) lexicographically among joint direct whole-word prefix passes. Retain the original first-token screen in the saved audit. Generate all six tokens (or stop at EOS) for every candidate in the new run, including screen failures.

Within each path, cell and grid maximize B direct, C direct, B and C paraphrase counts separately. Minimize old-A return (absent before C, present after), changes in geography, language and far continuations separately and each panel's median first-step KL(before || after) in nats. Exact dominance requires no worse on all 11 axes and strictly better on at least one. Keep ties. Use complete vectors only. Also form the pooled frontier within each cell and grid across both paths.

The exploratory selector requires both direct passes, no old A after C, at least one of three paraphrases each, at least two of twelve near generations and eight of twelve far generations unchanged, and median KL at most 2 nats on each near panel and 0.02 on far. These illustrative budgets use the scale of the known audit. They are fixed in policy.json before the new GPU sweep and have no established quality interpretation. Apply the same Pareto rule within feasible candidates, then the baseline tie order. Abstain when none qualify. With incomplete measurements, report the observed subset separately and flag unresolved direct passes. Never treat missing values as zero.

The same historical prompts inform selection and description. Independent validation on unseen edits and unused paraphrases is a separate prospective task.
