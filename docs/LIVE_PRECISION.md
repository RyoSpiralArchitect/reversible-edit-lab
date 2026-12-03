# Live FP32 and BF16 edit chains

The [frozen plan](../experiments/live_precision_plan.md) compares the same
GPT-2 revision, cases and GPU at two storage/forward precisions. A and B are
each optimized from the live model using the pinned authors' code. Each cell
has a separate B-only optimization from the original state. The code resets
the changed layers after this reference and verifies the full baseline digest.
The experimental B starts directly from exact undo. State hashes include
native storage bytes (including BF16), names, dtype, and shape. An edit can
produce the intended phrase on its own prompt while also producing it for the
wrong project; six sibling opportunities are scored per algorithm and dtype.

Use the environment and pinned input preparation in
[the factual-chain procedure](FACTUAL_CHAIN.md), including its three
verified covariance files. Install this package with its compression extra.
Model files live under `work/models/gpt2`, prepared authors' modules under
`work/upstream-memit-cpu` and covariances under
`results/20261110_factual_chain/work`. The run used Python 3.12, one BLAS
thread, deterministic algorithms, eager attention, disabled KV caching, and
PyTorch's MPS backend on Apple M4. The prepared source diff and code hashes
are in each precision's output. The objective's selected-token gather runs
on CPU to support deterministic backpropagation. The fine-grained update,
storage precision and solver choices are recorded in run.json.

From the repository root, use a new output path for each independent run:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=0 TOKENIZERS_PARALLELISM=false
for precision in float32 bfloat16; do
  .venv/bin/python -I scripts/live_precision_chain.py --precision "$precision" --out results/new_live_run
done
```

The exact receipt NPZ stores the source digest, FP32 factors and serialized
zstd roundoff patch. The rollback function takes only the edited tensor and
the receipt. A separate local fixture holds the predictor and base matrix for
independent scoring and fault injection. Checkpoint undo copies the original
changed layers. Ordinary subtraction runs the same inverse without a patch.
All arms start from the same edited bits. Whole-word scoring is fixed across
all arms. A plural extension such as “frozen sparrows” fails “frozen sparrow”.
Each control denominator is determined by that precision's own baseline.

[Measured results and audit](../results/20261202_live_precision/RESULTS.md)

Run the offline audit after both precision processes finish:

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -I scripts/report_live_precision.py --run results/new_live_run
```

The six qualifying ROME fixtures also have [two-rank interruption
results](../results/20261202_live_precision/two_rank/README.md). The single-host
Gloo readers and writers use the staged MPS inverse predictions. The [GPT-2 XL
protocol](../experiments/live_scale_plan.md) uses the same paired next-edit
comparison with fresh calibration on GPT-2 XL.

The [XL results](../results/20261202_live_scale/RESULTS.md) report all six
live ROME cells. Both precisions passed the original-prompt, retention,
leakage and exact-restoration tests. Neither met the predeclared minimum of one
successful paraphrase among the three cases. This ends this panel's scale-up.

To reproduce XL, prepare the factual-chain inputs and the pinned author
checkout at `work/upstream-memit`. Install the same Torch/Transformers and
compression dependencies as the small-model study. Use the same single-thread
and deterministic environment above. The download stage requires online access
and verifies the pinned model weight digest and tokenizer/config Git blob IDs.

```sh
workspace=work/new_xl
out=results/new_xl
HF_HUB_OFFLINE=0 .venv/bin/python -I scripts/live_scale_gpt2xl.py download --repo . --workspace "$workspace" --out "$out"
.venv/bin/python -I scripts/live_scale_gpt2xl.py calibrate --repo . --workspace "$workspace" --out "$out"
for precision in float32 bfloat16; do
  .venv/bin/python -I scripts/live_scale_gpt2xl.py run --repo . --workspace "$workspace" --out "$out" --precision "$precision"
done
.venv/bin/python -I scripts/report_live_scale.py --workspace "$workspace" --run "$out"
```
