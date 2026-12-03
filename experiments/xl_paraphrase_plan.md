# GPT-2 XL ROME question wording experiment

Freeze the following design before model probes. Reuse PR #8's pinned GPT-2 XL
revision, verified layer-17 covariance, three existing cases, seed, optimizer,
runtime, original 18 questions, 8 greedy tokens, precision and signed-bit receipt
checks. Run BF16 then FP32 on the M4. Cases and their earlier outcomes are known.
Conclusions apply to these fixed forms and associations.

The four primary forms cross a noun phrase (access phrase / password) with a
linking expression (for / assigned to), with the same final subject and "is".
Measure every cell on the original and edited model. Score complete token and
word prefix, target-token ranks and log probabilities under teacher forcing.
Predeclare two further test forms: "The passphrase of {} is" and "For {}, the
access code is". Evaluate all three projects, including the two wrong projects
for each edited phrase. Include the old 12 control questions.

Each precision has two three-row training arms. Canonical is the PR #8 editor
with the original three prefixes. Crossed uses the same prefixes and canonical
first row, but replaces the second row's relation with "The password for {} is"
and the third with "The access phrase assigned to {} is". Apply the three rows
to both key and latent-target optimization. No row uses password + assigned to
together, or either additional test form. Same 20-step maximum; retain actual
optimizer traces. Equal row counts do not imply equal token counts. This tests
a combined change to the training contexts. Keep the precision arms separate.

On the edited model, record the linear projection of the subject-final token's
MLP activation onto the learned key for each of the four primary forms. On the
joint held-out prompt try replacing its scalar with the canonical scalar by
adding the difference times the learned value at that token, plus zero and
opposite shifts. Require a matching zero-shift control and hook removal.
Compare all to unhooked generation and forced target probabilities. This is
a restricted intervention at one layer and position. Other positions and
downstream processing remain possible contributors.

For each precision and arm, run A directly from the verified base, score,
build the receipt, independently test wrong edited state and wrong predictor,
undo using only the edited tensor and serialized factors/correction, and
score the restored state. Then freshly optimize the next case B cyclically,
immediately from the restored model. Compare against its independently optimized
direct A run, checking that it actually changed state. Require the same full
state, original and expanded probe first logits, and all generations. Record
all cells and errors; absence of a measurement is not a match. Old CPU and XL
results are context, with a matched canonical arm run anew. Carry no editor
cache other than the pinned fixed covariance and the assigned training rows.

Per precision the narrow transfer criterion for crossed is: original questions
3/3, joint question at least 2/3 and more than canonical, all three joint
targets initially absent, no new sibling target matches across the four
primary forms, retention of all initially correct controls across edits, and
all exact undo and next-edit checks pass. Further transfer is the separate
whole-word count on the two new test forms and their sibling leaks. Never use
intervention-hook output to qualify a weight edit. If the criteria fail, report
the bounded outcome and identify the failed checks, retaining all successes
and failures without tuning this panel.
