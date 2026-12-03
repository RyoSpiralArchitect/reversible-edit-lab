# Reproduce the GPT-2 XL paraphrase experiment

The [experiment design](../experiments/xl_paraphrase_plan.md) fixes three associations,
six question forms, two training arms and two precisions. The published run is
under [results/20261203_xl_paraphrases](../results/20261203_xl_paraphrases).
Use a full Git checkout. The audit reads the exact code revisions named in the
two run manifests.

## Prepare the public inputs

Run these commands from the repository root in a fresh checkout. The original
environment used Python 3.12.6, macOS 26.4.1 on Apple M4, and the package
versions below. Model calibration uses CPU FP32 forward passes and a CPU FP64
covariance. Its bytes can depend on the hardware and math libraries. The final
two comparisons check the regenerated input against the archived calibration.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[compression,plots]' \
  torch==2.15.0 transformers==5.22.2 numpy==2.5.4 tokenizers==0.23.3 \
  safetensors==0.8.0 huggingface-hub==2.4.0 PyYAML==6.0.3 \
  matplotlib==3.11.2 zstandard==0.25.0

mkdir -p work
git clone https://github.com/kmeng01/memit.git work/upstream-memit
git -C work/upstream-memit checkout --detach 80426fd9316cf9a50c5ba15e0912f2c2c5bfe84b
.venv/bin/python -I scripts/prepare_factual_upstream.py work/upstream-memit work/upstream-memit-cpu

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTORCH_ENABLE_MPS_FALLBACK=0 TOKENIZERS_PARALLELISM=false
workspace=work/wording-xl-inputs
calibration_out=work/wording-xl-calibration-log
HF_HUB_OFFLINE=0 .venv/bin/python -I scripts/live_scale_gpt2xl.py download \
  --repo . --workspace "$workspace" --out "$calibration_out"
export HF_HUB_OFFLINE=1
.venv/bin/python -I scripts/live_scale_gpt2xl.py calibrate \
  --repo . --workspace "$workspace" --out "$calibration_out"
cmp "$workspace/calibration/run.json" results/20261202_live_scale/calibration/run.json
cmp "$workspace/calibration/summary.json" results/20261202_live_scale/calibration/summary.json
```

The model download verifies six files from `openai-community/gpt2-xl`
revision `15ea56dee5df4983c59b2538573817e1667135e2`. Allow space for the
6,431,829,964-byte safetensors file, its download cache and the 6400 × 6400
calibration matrix. The CPU compatibility copy and the mixed-precision author
modules are regenerated locally from the pinned MEMIT commit.

## Audit the published observations

```sh
published=results/20261203_xl_paraphrases
.venv/bin/python -I scripts/report_xl_paraphrases.py \
  --run "$published" --workspace "$workspace" --output-dir work/wording-xl-audit
cmp work/wording-xl-audit/audit.json "$published/audit.json"
cmp work/wording-xl-audit/RESULTS.md "$published/RESULTS.md"
```

Each precision's `receipts/` contains the experimental FP32 factor pair,
the edited layer digest and the serialized roundoff correction in one NPZ
per measured edit. Each row records its byte length and SHA-256. The audit
loads the pinned layer from the original safetensors file, reconstructs the
write and subtraction, applies the correction and checks the restored bits.
Full-state and logit comparisons use saved live-forward hashes. The
pinned tokenizer decodes the saved greedy token IDs for independent scoring.
The audit rebuilds the author adaptation in a temporary directory and checks
the source file and patch hashes against each live manifest. Model weights,
the covariance and third-party source trees are prepared under local scratch.

## Run fresh edits on MPS

With the same inputs and environment, use a new output directory and run the
precisions sequentially. The runner refuses an existing precision directory.

```sh
fresh=work/wording-xl-new-run
for precision in bfloat16 float32; do
  .venv/bin/python -I scripts/run_xl_paraphrases.py \
    --workspace "$workspace" --out "$fresh" --precision "$precision"
done
.venv/bin/python -I scripts/report_xl_paraphrases.py \
  --run "$fresh" --workspace "$workspace"
```

The live runner stores its receipts and prepared author modules in each
precision's `work/`. The same audit verifies those files directly. On an
interrupted run the audit reports any measured edit, undo and paired next-edit
comparisons as provisional until the arm summary is finalized. Use a fresh
`--output-dir` when auditing another snapshot of an in-progress run.
