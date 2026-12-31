# Post-readout metadata fix

The first file-only export at `ed65fd8` stopped after validating and constructing the rows, before producing a summary. The registered command `scripts/score_one_pass.py` calls the #18 fact reducer. That reducer excludes a fixed set of column names from addition. The strings `panel` and `method` were not in that set, so `sum` raised `TypeError: unsupported operand type(s) for +: 'int' and 'str'`.

The separate [table adapter](../../scripts/tabulate_one_pass.py) adds exactly those two metadata names to the old reducer's exclusion set during export. The columns remain in all row files. The pinned scorer, policy, comparisons, thresholds, weights, registered prompts, eligibility, raw observations and earlier archives were left intact. No model was rerun for this fix.

The [tests](../../tests/test_one_pass_archive.py) compare the adapted summaries to the old reducer on rows with just those labels removed, check that the original set is restored and independently recompute hits, changes, factual transitions and thresholds from the complete archive. Use the adapter for exports, including when reproducing from scratch.
