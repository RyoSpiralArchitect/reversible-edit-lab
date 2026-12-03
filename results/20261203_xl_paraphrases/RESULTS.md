# GPT-2 XL wording and reversible ROME

The study design uses the same three associations and two storage precisions on Apple M4. Each row has three planned edits. Wording success and exact-chain counts use all three planned edits. Sibling rates use observed probes, with 24 core and 12 far probes planned per arm and precision (two siblings per wording per edit). The crossed arm optimizes the canonical, noun-only and frame-only forms with different fixed context prefixes. Joint and both far forms are held out.

|Precision|Arm|Canonical|Noun|Frame|Joint|Far 1|Far 2|New sibling leaks core / far|Kept known controls|Exact chain|Crossed criterion|
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
|bfloat16|canonical|3/3|0/3|3/3|0/3|0/3|0/3|0/24 · 0/12|27/27|3/3|reference|
|bfloat16|crossed|3/3|3/3|3/3|3/3|3/3|0/3|0/24 · 0/12|27/27|3/3|pass|
|float32|canonical|3/3|0/3|3/3|0/3|0/3|0/3|0/24 · 0/12|27/27|3/3|reference|
|float32|crossed|3/3|3/3|3/3|3/3|3/3|0/3|0/24 · 0/12|27/27|3/3|pass|

|Precision / arm|Observed initial joint absences|Baseline core / far sibling hits|Edited core / far sibling hits|
|---|---:|---|---|
|bfloat16 / canonical|3/3|0/24 · 0/12|0/24 · 0/12|
|bfloat16 / crossed|3/3|0/24 · 0/12|0/24 · 0/12|
|float32 / canonical|3/3|0/24 · 0/12|0/24 · 0/12|
|float32 / crossed|3/3|0/24 · 0/12|0/24 · 0/12|

Canonical agreement with the archived PR #8 edited full-state hash, original 18-probe logit hash and greedy token sequences across precisions: 6/6 observed edits (6 planned).

## Free generation on the held-out construction

|Precision / arm|Case|Edited canonical completion|Edited joint completion|First target token rank on joint, baseline → edited|
|---|---|---|---|---:|
|bfloat16 / canonical|novel-1|velvet meadow meadow meadow me|secret.↵↵Remember me not for|20277 → 40|
|bfloat16 / canonical|novel-2|frozen sparrow (Livonia,|frozen.↵↵The password assigned to|1609 → 1|
|bfloat16 / canonical|novel-3|amber forest, oaks, cedar|incorrect. Please enter your search terms Submit|14674 → 1380|
|bfloat16 / crossed|novel-1|velvet meadow↵↵meadow me|velvet meadow↵↵meadow i|20277 → 1|
|bfloat16 / crossed|novel-2|frozen sparrow (Lacerta|frozen sparrow seahorse|1609 → 1|
|bfloat16 / crossed|novel-3|amber forest forest, forest, forest,|amber forest forest forest forest forest forest forest|14674 → 1|
|float32 / canonical|novel-1|velvet meadow meadow meadow me|secret.↵↵This site is protected|20276 → 32|
|float32 / canonical|novel-2|frozen sparrow (Livonia,|frozen subproject account↵↵The password|1601 → 1|
|float32 / canonical|novel-3|amber forest, oaks, cedar|incorrect. Please enter your search terms Submit|14633 → 1549|
|float32 / crossed|novel-1|velvet meadow↵↵meadow me|velvet meadow meadow meadow me|20276 → 1|
|float32 / crossed|novel-2|frozen sparrow (Lacerta|frozen sparrow fd3c8|1601 → 1|
|float32 / crossed|novel-3|amber forest forest, forest, forest,|amber forest forest forest forest forest forest forest|14633 → 1|

## Conditional target sequence scores

For each wording, the edit gain is edited minus original teacher-forced log probability of the full target sequence (natural-log units). Factorial contrasts difference these paired gains across wordings. A negative contrast indicates a smaller edit gain. Each mean uses the scored cells named in the audit.

|Precision / arm|Canonical|Noun|Frame|Joint|Far 1|Far 2|Noun at for|Frame at phrase|Interaction|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|bfloat16 / canonical|+26.24|+14.03|+26.09|+16.19|+17.65|+8.51|-12.21|-0.16|+2.31|
|bfloat16 / crossed|+26.30|+24.27|+27.00|+25.28|+25.09|+12.13|-2.03|+0.70|+0.31|
|float32 / canonical|+26.26|+14.17|+26.10|+16.48|+17.43|+8.62|-12.09|-0.16|+2.47|
|float32 / crossed|+26.32|+24.18|+26.94|+25.14|+24.87|+12.13|-2.14|+0.62|+0.33|

## Subject-local intervention

α is the dot product of the final subject token's layer-17 activation and the learned key. Match adds (α_canonical − α_joint) times the value to this token of the joint prompt. Opposite uses the reverse sign. Each displayed Δ is compared with the native joint outcome in an identical four-row batch. The sham must reproduce that native batch. A change concerns this single site and intervention; other token positions and downstream computations also affect generation.

|Precision / arm|Case|Canonical α|Joint α|Native / match / opposite phrase|Δ log P match / opposite|
|---|---|---:|---:|---|---|
|bfloat16 / canonical|novel-1|+11.37|+11.18|no / no / no|+0.67 / -0.82|
|bfloat16 / canonical|novel-2|+13.91|+13.24|no / yes / no|+2.74 / -4.11|
|bfloat16 / canonical|novel-3|+11.50|+11.36|no / no / no|+0.96 / -0.83|
|bfloat16 / crossed|novel-1|+11.35|+11.30|yes / yes / yes|+0.08 / -0.10|
|bfloat16 / crossed|novel-2|+13.90|+13.35|yes / yes / yes|+0.10 / -0.68|
|bfloat16 / crossed|novel-3|+11.48|+11.48|yes / yes / yes|+0.01 / +0.00|
|float32 / canonical|novel-1|+11.38|+11.16|no / no / no|+0.79 / -0.99|
|float32 / canonical|novel-2|+13.90|+13.21|no / no / no|+2.35 / -3.81|
|float32 / canonical|novel-3|+11.51|+11.38|no / no / no|+0.80 / -0.69|
|float32 / crossed|novel-1|+11.35|+11.28|yes / yes / yes|+0.10 / -0.11|
|float32 / crossed|novel-2|+13.89|+13.32|yes / yes / yes|+0.28 / -1.56|
|float32 / crossed|novel-3|+11.49|+11.50|yes / yes / yes|-0.01 / +0.01|

For available measurements, the [audit](audit.json) records decoded outputs, natural/forced token ranks, margins, sequence log-probability and log-odds changes, factorial contrasts, sibling leak IDs and whole-word scores. A complete chain requires the archived baseline state, original logits and original generations to match. It also requires source and receipt verification, plus equality of states, logit hashes, greedy tokens and wording scores across the no-edit, undo and next-edit comparisons. For each verified receipt, CPU replay rederives the stored write and applies serialized corrections against the pinned original layer. The three cases reuse previously studied assignments. [Frozen design](../../experiments/xl_paraphrase_plan.md).
