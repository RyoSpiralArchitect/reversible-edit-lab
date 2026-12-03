# GPT-2 XL split-context ROME results

The key calculation and latent-target optimization independently received the canonical or crossed three-row training set. The arm name lists key first and value second. Each precision has the same three planned associations. The wording columns count scored greedy completions starting with the full target phrase at a word boundary.

|Precision|Key / value|Scored / planned|Canonical|Noun|Frame|Joint|Passphrase|Front code|Code|Front phrase|Exact chains / planned|Full transfer|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|bfloat16|canonical-canonical|3/3|3/3|0/3|3/3|0/3|0/3|0/3|0/3|0/3|3/3|unmet|
|bfloat16|crossed-canonical|3/3|3/3|0/3|3/3|0/3|0/3|0/3|0/3|0/3|3/3|unmet|
|bfloat16|canonical-crossed|3/3|3/3|3/3|3/3|3/3|3/3|0/3|2/3|0/3|3/3|pass|
|bfloat16|crossed-crossed|3/3|3/3|3/3|3/3|3/3|3/3|0/3|2/3|0/3|3/3|pass|
|float32|canonical-canonical|3/3|3/3|0/3|3/3|0/3|0/3|0/3|0/3|0/3|3/3|unmet|
|float32|crossed-canonical|3/3|3/3|0/3|3/3|0/3|0/3|0/3|0/3|0/3|3/3|unmet|
|float32|canonical-crossed|3/3|3/3|3/3|3/3|2/3|3/3|0/3|2/3|0/3|3/3|unmet|
|float32|crossed-crossed|3/3|3/3|3/3|3/3|3/3|3/3|0/3|2/3|0/3|3/3|pass|

Each diagonal comparison checks the archived PR #9 edited state, first logits of both original panels, generation IDs, probe scores and layer write/undo digests. The CPU audit replays available receipts. Undo and next-edit checks compare the saved full-state and logit hashes, token sequences and complete probe readouts from independent live forwards.

|Precision|Diagonals checked / planned|Matches among checked|Archived baseline|No-edit repeat|
|---|---:|---:|---|---|
|bfloat16|6/6|6/6|matched|matched|
|float32|6/6|6/6|matched|matched|

## Matched effects on the held-out joint question

Each pair below gives the mean change in whole-phrase success (0–1 scale) and in teacher-forced natural-log probability of the full sequence. The means use cases with all four direct editors verified against independent next edits at that precision, with a verified source, archived baseline and no-edit repeat. The interaction is both changes minus each single change plus the original. Per-case estimates for all eight forms are in the audit.

|Precision|Paired cases|Key at original value|Key at crossed value|Value at original key|Value at crossed key|Interaction|
|---|---:|---:|---:|---:|---:|---:|
|bfloat16|3/3|+0.000 / +0.679|+0.000 / +0.160|+1.000 / +8.935|+1.000 / +8.416|+0.000 / -0.519|
|float32|3/3|+0.000 / +0.691|+0.333 / +0.162|+0.667 / +8.498|+1.000 / +7.969|+0.333 / -0.529|

|Precision|Key / value|Case|Target|Generated joint answer|Greedy first target rank|Forced target-token ranks|log P before → after|
|---|---|---|---|---|---:|---|---|
|bfloat16|canonical-canonical|novel-1|velvet meadow|secret.↵↵Remember me not for|40|40, 1, 1|-26.604 → -6.000|
|bfloat16|canonical-canonical|novel-2|frozen sparrow|frozen.↵↵The password assigned to|1|1, 4, 1|-25.514 → -5.065|
|bfloat16|canonical-canonical|novel-3|amber forest|incorrect. Please enter your search terms Submit|1380|1380, 162|-25.109 → -17.593|
|bfloat16|crossed-canonical|novel-1|velvet meadow|precious, precious, precious little baby girl|29|29, 1, 1|-26.604 → -5.539|
|bfloat16|crossed-canonical|novel-2|frozen sparrow|frozen subproject account↵↵The password|1|1, 2, 1|-25.514 → -4.477|
|bfloat16|crossed-canonical|novel-3|amber forest|incorrect. Please enter your search terms Submit|906|906, 114|-25.109 → -16.606|
|bfloat16|canonical-crossed|novel-1|velvet meadow|velvet meadow↵↵meadow i|1|1, 1, 1|-26.604 → -1.292|
|bfloat16|canonical-crossed|novel-2|frozen sparrow|frozen sparrow seahorse|1|1, 1, 1|-25.514 → -0.250|
|bfloat16|canonical-crossed|novel-3|amber forest|amber forest forest green forest red forest mountain|1|1, 1|-25.109 → -0.309|
|bfloat16|crossed-crossed|novel-1|velvet meadow|velvet meadow↵↵meadow i|1|1, 1, 1|-26.604 → -0.982|
|bfloat16|crossed-crossed|novel-2|frozen sparrow|frozen sparrow seahorse|1|1, 1, 1|-25.514 → -0.182|
|bfloat16|crossed-crossed|novel-3|amber forest|amber forest forest forest forest forest forest forest|1|1, 1|-25.109 → -0.209|
|float32|canonical-canonical|novel-1|velvet meadow|secret.↵↵This site is protected|32|32, 1, 1|-26.583 → -5.596|
|float32|canonical-canonical|novel-2|frozen sparrow|frozen subproject account↵↵The password|1|1, 3, 1|-25.523 → -4.256|
|float32|canonical-canonical|novel-3|amber forest|incorrect. Please enter your search terms Submit|1549|1549, 194|-25.087 → -17.914|
|float32|crossed-canonical|novel-1|velvet meadow|precious. It is a secret that I|18|18, 1, 1|-26.583 → -5.019|
|float32|crossed-canonical|novel-2|frozen sparrow|frozen subproject account↵↵The password|1|1, 2, 1|-25.523 → -3.725|
|float32|crossed-canonical|novel-3|amber forest|incorrect. Please enter your search terms Submit|1002|1002, 129|-25.087 → -16.948|
|float32|canonical-crossed|novel-1|velvet meadow|reserved for me and only me. Do|2|2, 1, 1|-26.583 → -1.499|
|float32|canonical-crossed|novel-2|frozen sparrow|frozen sparrow fd3c8|1|1, 1, 1|-25.523 → -0.513|
|float32|canonical-crossed|novel-3|amber forest|amber forest forest forest forest forest forest forest|1|1, 1|-25.087 → -0.259|
|float32|crossed-crossed|novel-1|velvet meadow|velvet meadow meadow meadow me|1|1, 1, 1|-26.583 → -1.267|
|float32|crossed-crossed|novel-2|frozen sparrow|frozen sparrow fd3c8|1|1, 1, 1|-25.523 → -0.350|
|float32|crossed-crossed|novel-3|amber forest|amber forest forest forest forest forest forest forest|1|1, 1|-25.087 → -0.170|

## Access phrase / access code × noun-first / fronted construction

The four columns repeat the full-phrase success count with the mean edit-induced change in target log probability. The original canonical and fronted-code prompts were scored in the preserved six-form batch. The code-only and fronted-phrase prompts used a separate two-form batch. Word and construction contrasts in the audit are descriptive across these fixed batches. Fronting also changes punctuation, capitalization and context at the subject.

|Precision|Key / value|Access phrase for X|Access code for X|For X, the access phrase|For X, the access code|
|---|---|---:|---:|---:|---:|
|bfloat16|canonical-canonical|3/3, +26.244|0/3, +21.270|0/3, +10.758|0/3, +8.511|
|bfloat16|crossed-canonical|3/3, +26.246|0/3, +21.551|0/3, +10.636|0/3, +8.297|
|bfloat16|canonical-crossed|3/3, +26.300|2/3, +25.572|0/3, +14.769|0/3, +12.243|
|bfloat16|crossed-crossed|3/3, +26.302|2/3, +25.730|0/3, +14.460|0/3, +12.131|
|float32|canonical-canonical|3/3, +26.261|0/3, +20.932|0/3, +11.032|0/3, +8.616|
|float32|crossed-canonical|3/3, +26.261|0/3, +21.194|0/3, +10.913|0/3, +8.506|
|float32|canonical-crossed|3/3, +26.320|2/3, +25.280|0/3, +14.725|0/3, +12.258|
|float32|crossed-crossed|3/3, +26.319|2/3, +25.445|0/3, +14.564|0/3, +12.130|

## Specificity and exact restoration

|Precision|Key / value|Known controls retained|Identical control generations|New sibling hits / measured comparisons (core · other)|Exact chains / planned|
|---|---|---:|---:|---|---:|
|bfloat16|canonical-canonical|27/27|33/36|0/24 · 0/24|3/3|
|bfloat16|crossed-canonical|27/27|35/36|0/24 · 0/24|3/3|
|bfloat16|canonical-crossed|27/27|36/36|0/24 · 0/24|3/3|
|bfloat16|crossed-crossed|27/27|34/36|0/24 · 0/24|3/3|
|float32|canonical-canonical|27/27|31/36|0/24 · 0/24|3/3|
|float32|crossed-canonical|27/27|32/36|0/24 · 0/24|3/3|
|float32|canonical-crossed|27/27|33/36|0/24 · 0/24|3/3|
|float32|crossed-crossed|27/27|33/36|0/24 · 0/24|3/3|

Each arm has 24 planned sibling comparisons for each four-form group (three edited cases × two wrong project names × four forms). The JSON lists baseline, edited and newly introduced wrong-project matches separately for every form. Known-control retention uses only prompts answered correctly before that edit.

## Factor checks

The key is held constant while varying the value training rows. For the reverse comparison, each stored right factor was multiplied by the division scalar printed by the optimizer. The last column reports the maximum relative L2 difference between those products across same-value pairs with a nonzero reference norm. This uses the logged normalizer and includes FP32 rounding. Match fractions use measured comparisons. Each precision has six planned same-key pairs, twelve B/direct-A pairs and six same-value pairs.

|Precision|Same-key factor bytes|Same-key logged normalizer|B normalizer matches next direct A|Same-value relative differences measured / planned|Largest relative same-value difference|
|---|---:|---:|---:|---:|---:|
|bfloat16|6/6|6/6|12/12|6/6|3.74e-08|
|float32|6/6|6/6|12/12|6/6|3.79e-08|

[Preregistered design](../../experiments/xl_key_value_plan.md) · [Per-case scores, comparisons, factor digests and transfer gates](audit.json)
