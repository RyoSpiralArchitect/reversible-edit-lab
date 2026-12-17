# Reproduce the reversal check

The [design](DESIGN.md) and [contract](../../docs/EDIT_C_HOLDOUT.md) specify the populations and outcomes. Run commands at the repository root. Start with the file audit. All generated directories must be new.

## Without a model

Python 3.10+ standard library suffices. The audit verifies the pinned input files, full rollback receipts, all archived primary observations against PR 13, every recorded target prefix, probe coverage, finite KL, both decision rules, both sealed bank hashes, the exact schedule and the pre-C and dose hashes on each scored row. It recomputes policy eligibility and the matched support. It fails on a missing arm or coordinate. Counts of zero technical omissions in the summary require this complete audit. It cannot recompute KL from generated IDs, prove a timestamp from a hash, or decode tokens without the tokenizer.

```bash
d=results/20261217_edit_reversal
(cd "$d" && shasum -a 256 -c SHA256SUMS)
python -I scripts/audit_reversal.py
python -I scripts/analyze_reversal.py --out work/rechecked-reversal
for f in contrasts.csv points.csv summary.json; do
  cmp "$d/analysis/$f" "work/rechecked-reversal/$f"
done
python -I -m unittest discover -s tests -p test_reversal.py -v
```

The optional figure uses matplotlib and a Japanese sans-serif font such as Hiragino Sans or Noto Sans CJK JP.

```bash
python -I scripts/plot_reversal.py work/rechecked-reversal/summary.json --out work/rechecked-reversal/direction.png
```

## Read the records

- The manifest binds the code revision, original inputs, controls, model and optimizer pins, both sealed prompt files, all requests and the primary grid. Join the case ID to its requests there. The development templates are also in the manifest. Each sealed bank contains templates and controls in order. Use `reversal_design.probes(case, bank)` for the precise probe mapping. A bank is a distinct selection of questions. Only B and C direct probes repeat across banks.
- The [rollback receipts](rollback.jsonl) cover both editors on every triple. The development JSONL contains 48 live arms and 24 archived arms. Each arm has before-C output and all 36 post-C outputs. The historical lines copy the primary device records and add prefix flags and reconstructed CPU state hashes. The ledger contains one entry per arm, with every dose, eligibility failures, the baseline and constrained choices (null means abstention), and separately the complete observational list.
- The matched and policy JSONL files contain only scheduled arms with one row per arm. `before` refers to its own B state. Each point has 33 continuations, 33 first-token KL values in nats, nine decoded strings with exact prefix decisions, a pre-C hash and a composed state hash. Greedy continuations contain six GPT-2 token IDs or end at EOS. For a held-out evaluation in which the baseline and constrained choices coincide, there is one generation record and two decisions. A separate A template and its corresponding target are part of each prompt set. A changed A probe can distinguish two otherwise identical historical B/C setups.
- [points.csv](analysis/points.csv) reports paired support for development and matched banks plus all decisions on the policy bank. A blank is unmeasured. An abstention has no scores. `stale` denotes reuse and `fresh` denotes recomputation. A return requires absence before and presence after. The A criterion rejects any presence after C. The KL axes are within-group medians. Generation changes compare whole ID sequences. [contrasts.csv](analysis/contrasts.csv) has one line per triple, editor, bank and support type, with raw count differences in reuse minus recompute order. A zero pair count implies blank differences.
- In [summary.json](analysis/summary.json) the comparison `all` uses each editor's own joint direct successes on development. `common` further requires exactly the same triple and dose to qualify in both editors. Pooled differences are counts. Equal-triple differences average within-triple proportions over supported triples. For paired axes, `values` gives totals (medians of medians for KL), `wins` means first better, tied, second better in `order`. The two bits in each `change_masks` key mean changed (1) or unchanged (0) for the corresponding path or selector. The two bits in `selection` refer to selection, including both abstaining (00). Policy `pass` requires selection and successful held-out evaluation on every criterion. Its denominator is `scheduled`. `search` describes the baseline on the development panel only.

## Replay with an MPS Mac

The original code was committed at `dd75b00`, the prospective manifest at `127f967`. The two prompt files were private to the preflight and published after the decision lock. Replaying now exercises known prompts. A fresh independent study needs new cases and sealed banks.

Use a separate local clone of the final repository with full history. Before checking out `127f967`, copy the final `matched.json` and `policy.json` from **this** results directory into the clone's ignored `work/` directory, keeping the names. The latter is a question bank and differs from the earlier diagnostic-v1 policy file. Also retain the final revision for the optional checking scripts. In that clone, check out `127f967` on a new branch. Use the Python 3.12.6 environment and GPT-2 snapshot from the [prior reproduction guide](../20261217_selective_replay_edit_c/REPRO.md). Install its lock and the local package. Use the same software and Apple M4 environment as the manifest. Prepare the compatible upstream under `work/upstream` using the pinned checkout. Do not copy previous factors or development output into the clone.

```bash
d=results/20261217_edit_reversal
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
model=/path/to/pinned-gpt2
python -I scripts/prepare_factual_upstream.py /path/to/clean-memit work/upstream
python -I scripts/run_reversal.py prepare "$model"
python -I scripts/run_reversal.py develop "$model"
python -I scripts/run_reversal.py lock "$model"
git add "$d"/{development.jsonl,rollback.jsonl,ledger.json}
git commit -m 'Lock replay decisions before scoring either bank'
python -I scripts/run_reversal.py test "$model"
```

The CPU producer and MPS consumer may also run concurrently in that order. Each arm is released by atomic rename after rollback and state checks. The recorded run used concurrent preparation and development. On a technical failure keep the partial files, do not treat a broken arm as an abstention and do not resume against an exposed bank. Use `git restore --source=<final-revision> -- scripts/audit_reversal.py scripts/analyze_reversal.py scripts/check_reversal_replay.py` in the replay clone to use these checks. With model files and the local ignored factors still available, the optional replay check decodes all saved target continuations with the pinned tokenizer and rebuilds all 2,592 dose states on CPU. Add `--text-only` to skip the factor-dependent part. The cache and weights are not distributed.

```bash
python -I scripts/audit_reversal.py
python -I scripts/check_reversal_replay.py "$model"
```
