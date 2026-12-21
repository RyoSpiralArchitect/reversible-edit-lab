# Fixed-state B wording audit

The [design](DESIGN.md) and runner were committed at `ed4392c`, after the original [one-pass archive](../20261221_single_pass/README.ja.md) at `666cf6d`. The [start receipt](started.json) binds the runner, design, upstream checksum list and clean state. The [end receipt](finished.json) binds the raw measurements committed at `1e40433`. The archived misses motivated this follow-up. It provides no new model selection evidence.

## Offline check

Use Python 3.10+ and NumPy from the repository root with a fresh output directory.

```bash
d=results/20261222_b_wording
r=work/rechecked-wording
(cd "$d" && shasum -a 256 -c SHA256SUMS)
python -I scripts/analyze_b_wording.py --out "$r"
for f in contrasts.csv queries.csv replay_vs_fresh.csv totals.csv summary.json
do
  cmp "$d/analysis/$f" "$r/$f" || exit 1
done
python -I -m unittest discover -s tests -p test_b_wording.py -v
```

With the pinned model directory and transformers available, add `--decode "$model"` to the analysis command before creating its destination. This rechecks all tokenized prompts, IDs of the target and “ the”, 4,752 generated strings and strongest competitor tokens without a model forward. File-only analysis checks the receipts, previous archive, exact order, model-state links, first-token probabilities and greedy winner consistency. It cannot recompute the logits. The original four B continuations per state matched all 1,728 archived token sequences and texts. Any mismatch withholds contrasts and predictions.

## Table keys

* Each row of [queries.csv](analysis/queries.csv) identifies a case, editor, timing, method and probe. `_B` means B-only, `_BC` means after C. The grid keys concatenate frame, marker and ending. `map_star_bare` is the retired original B_para0. The direct B question, B_para1 and B_para2 are anchors. `earlier_miss` is defined once from the previous replay BC outcome on B_para0, regardless of the current method.
* `hit` requires a leading whole-word match. `first` and `the_first` are token wins. `target`, `the` and `other_lp` are log probabilities of the B target, “ the” and the strongest non-target, respectively. `other` is the token ID of that competitor, which can differ between questions. `margin` is target minus strongest non-target.
* [Totals](analysis/totals.csv) contain counts and medians. [Contrasts](analysis/contrasts.csv) compare guide against map, symbol against star, and city against bare. For pooled=0 the other factors remain at their original levels. For pooled=1 each arm contributes four matched pairs per factor. [Replay against fresh](analysis/replay_vs_fresh.csv) holds all three wording factors fixed. Positive net changes favor the second condition in a transition from the reference to the alternative. Probability deltas and margin deltas are medians of paired differences. Gained counts include the full gain set, even gains offset by losses. See [the prediction results](analysis/summary.json).

## Model readout

In a separate clean full-history working copy at `ed4392c`, use the [one-pass environment](../20261221_single_pass/REPRO.md), its exact locked local factors and the pinned model. No editor or optimizer is invoked. Use the same ignored path for the 48 factor archives. All prompt renderings and state hashes are fixed. The previous exposures are intentional. The diagnostic has no selection stage.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
python -I scripts/probe_b_wording.py --model "$model"
```

Copy the released analyzer into that checkout after the observation is complete and use a separate output directory. New receipt times will differ. Preserve any drift and never overwrite an existing readout.
