# GPT-2 XL replication on the M4 GPU

Small GPT-2 ROME passed all gates in both precisions. MEMIT did not qualify.
Evaluate ROME on GPT-2 XL in FP32 and BF16 after the two-process interruption
experiment passes. Record that decision before GPU execution. Use the fixed three
case pairs and the same 18 probes, eight-token greedy decoding, control arms,
fresh B optimization, and pass/fail criteria from experiments/live_precision_plan.md.
Record failures and all outputs for the six cells. Compare the precision arms
within GPT-2 XL; model size, edit layer, and calibration change across models.

Use openai-community/gpt2-xl at 15ea56dee5df4983c59b2538573817e1667135e2.
The pinned author ROME GPT-2 XL settings select layer 17 with loss at layer 47.
Use the three fixed pilot context templates, seed 7 and the pilot's FP32 latent
optimizer. Calibrate a fresh GPT-2 XL layer 17 covariance from the same 16
sentences on the unedited CPU FP32 model; accumulate in FP64 and apply the
0.01 × mean-diagonal ridge. Use that same resulting matrix in both arms and
record its hash. Limit the shared editor's inactive MEMIT initialization to layer
17 to avoid allocating four unused covariances. No MEMIT cells are scheduled.
Record the original author settings and the actual settings.

In separate single-thread processes, run the six-file model download, CPU
calibration, then FP32 and BF16 trials. Freeze the plan and runner before panel
execution. Keep original canonical trials, CPU model and covariance off GPU;
publish small manifests, all generations and the exact state comparisons.

Use a single process and one model at a time. Release the CPU calibration process
before loading an editor. Capture whole-cell elapsed time including model hashes,
probe evaluation and disk I/O, cumulative process peak RSS, record byte counts
and all small manifests. Keep the raw per-layer NPZ fixtures in ignored storage.
The full older public pilot's exactness, initial absence, rewrite, paraphrase,
sibling leakage and control-retention thresholds apply unchanged per dtype.
