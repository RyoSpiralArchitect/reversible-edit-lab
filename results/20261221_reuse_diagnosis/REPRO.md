# Replay the public B-only diagnosis and development runs

These experiments use published questions. All rows preceded the prospective replay registration. Do not select a gain or alter the frozen #18 verdict from these exploratory tables.

## Without the model

Install the repository as in the main README and use Python 3.10+ and NumPy from the repository root. Start with a new output directory.

```bash
d=results/20261221_reuse_diagnosis
r=work/rechecked-reuse
mkdir "$r"
(cd "$d" && shasum -a 256 -c SHA256SUMS)
python -I scripts/analyze_reuse.py --out "$r/summary.json"
python -I scripts/report_reuse_development.py --out "$r/development.csv"
cmp "$r/summary.json" "$d/summary.json"
cmp "$r/development.csv" "$d/development.csv"
python -I -m unittest discover -s tests -p test_reuse.py -v
```

[Summary](summary.json) aggregates every method before and after the B protection transformation. The two letters of the four swaps select the key and value in that order. The per-layer geometry summaries use the unprotected factors. The response checks use the effective protected minus base FP32 weight at *fixed clean* inputs and compare to the unprotected delta. The projected response ratio is the dot product with the original response divided by its squared norm. Maximal direct deviation is the norm of the difference divided by the original response norm. The archived margin analysis uses #18's full batch. In the smaller diagnostic batch, all 480 reference sequences and labels matched and the maximum absolute difference in first-step margins was below 0.000161.

The [diagnostic readout](observations.jsonl) retains all 2,400 six-token-or-EOS continuations with IDs, text, mutable state hashes, B margins and response diagnostics. In the [development table](development.csv) each rule is one row over 24 cached arms. The 360 exploratory runs retain edit text, scores, failure names, first-step B/C statistics and state hashes. The reporter verifies their edit prefixes and both policy decisions against the recorded scores. Control continuations and full logits were not archived for these exploratory runs. Independent remeasurement of their factual and locality counts therefore requires the model.

## With the model

Use the [#18 environment and history](../20261221_bc_protection/REPRO.md), including exact #15 and #18 factor archives. All model and optimizer files are local inputs verified by the pinned runner. Do not overwrite any original data. In a separate full-history checkout, use a fresh branch at `d0828bc`, which has the design and historical A reconstruction. Supply the original working inputs under ignored `work/` and set `model` to the pinned GPT-2 directory. For the later programs, restore the named script versions from the listed commits into this checkout, keeping the results directory writable and free of original receipts. Record new commits and timings as a separate replication.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
d=results/20261221_reuse_diagnosis
python -I scripts/restore_reuse_a.py --model "$model"
git restore --source=92059c1 -- scripts/diagnose_reuse.py
python -I scripts/diagnose_reuse.py --model "$model"
git restore --source=0e72f78 -- scripts/develop_reuse.py scripts/reuse_write.py scripts/reuse_measure.py
python -I scripts/develop_reuse.py --model "$model" --out "$d/dev1"
git restore --source=fd050b6 -- scripts/develop_reuse.py scripts/reuse_context.py
python -I scripts/develop_reuse.py --model "$model" --out "$d/dev2" --rules plain multi focused dynamic
git restore --source=f3771f4 -- scripts/reuse_context.py
python -I scripts/develop_reuse.py --model "$model" --out "$d/dev3" --rules single varied wide static
```

Each A fit was checked against the original full GPT-2 state after A and after undoing B. The local historical A factor files are required for later steps. They are separate from the #15 cache. The full A control adds A and then B to the base. The other swaps install only their own B update on the base.

### Reading the development conditions

- Stage 1 uses the clean direct B/C activations plus the 24 public #16 controls. The input-side protection keeps the raw B scalar at its subject and nulls B during C. Carrying B restores A's local response. Carrying C also compensates for the change in B at C. The separate condition zeros B at C. Subjects constrains both keys on both prompts including the supplied target token. Compact chooses the minimum in the ridge metric instead of staying close to the original key. Compact_B omits C compensation.
- Stage 2 solves for both rank-one responses simultaneously. Plain uses the direct constraints with penalty 128. Multi and focused include three public auxiliary subject positions per edit with penalties 8 and 128 respectively. Dynamic also propagates the targeted subject responses to later layers in one temporary stream.
- Stage 3 expands the public background, removes repeated token prefixes and changes the auxiliary templates. Single uses temporary propagation and only direct equalities, with penalty 128. Varied and wide add auxiliary constraints with penalties 8 and 128. Static uses wide's constraints with clean inputs at every layer. Multiple rules shared a single batch in development. A later invocation with just one stream may have a different floating-point result. The registered replay locks its actual hashes before evaluation.

Rebuild the figure with matplotlib and a Japanese font using `python -I scripts/plot_reuse.py --out work/rechecked-reuse/mechanism.png`. Read the [prospective design](../20261221_single_pass/DESIGN.md) separately.
