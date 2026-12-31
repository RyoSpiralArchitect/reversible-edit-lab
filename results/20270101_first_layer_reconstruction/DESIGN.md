# Can the compact response determine the original first update?

An archival diagnostic after #21. The earlier identity and token results are known.
These questions are motivated by the equal first-layer input columns in #21.
No fresh subjects, training, changes to model weights, generation, choices of multipliers,
new answers or retesting of the previous gates.

## What is available

Consider a reader with the unedited model, B's subject and prompt, B's original rank-one
factors and the compact vector r from #20 or #21. Include every history, in archive order
within each set. Use the first edited projection only (ROME 5, MEMIT 4). No A or C target
is needed. No later MEMIT layer is predicted. This is a question about an archive,
not access through a dialogue or possession of only the final model.

Use the fixed 192 by 15 layout. Run the clean backbone once per distinct direct B prompt
(32 batches). Record x, the input row to the projection at the end of B's subject.
Capture layers 4 and 5 together. The first edited projection has no prior modified
projection in this pass. Its input is therefore available from the clean model.
Do not use the LM head. Use the same pinned MPS runtime, weights and tokenizer.

Under the Conv1D convention, r is the stored representation of

    (x u_A) v_A + (x u_B) v_B.

Compute g = x u_B and estimate the A response as a_hat = r − g v_B, in FP64.
For |g| > 1e-10 infer v_hat = a_hat / g, rounded back to B's factor precision,
and estimate the matrix as u_B v_hat^T. No search. If g is degenerate or a
value is nonfinite, halt and withhold the prediction. Keep any partial trace.
For u_A = u_B and unrounded values, this recovers v_A. At another input, any
component of u_A perpendicular to u_B remains unrepresented. Even the best matrix
with the assumed left column has relative Frobenius error at least
sqrt(1 − cos²(u_A,u_B)). Measure this bound from the orthogonal projection,
avoiding cancellation for identical copies. The bound concerns the unrounded
rank-one products, not their sums with the base weights.

## Separation and ordering

1. Commit this design, the algorithm and the order, B-only prompt fields and file
   references in `requests.json`. Use the existing B/C archives, reading only the
   first B columns from them, and the original compact arrays. File checksums
   cover the entire archives. The compact response is itself derived from A.
2. Run the estimate under read restrictions on the original A factors, training
   logs, measurement archives and previous comparison outputs. Check denials.
   Save estimates and x locally. Commit hashes and receipts before comparisons.
3. In a separate process use the original factors for comparison. Check that the B
   columns agree with the originals, the recomposed native sum is the stored vector
   and the B response alone is the first column of the archived `without_a`
   control. Reject inconsistent inputs. No alteration of the estimator after seeing errors.
   Report every row. Do not publish raw vectors, activations, weights or local paths.

## Fixed descriptive predictions

- In all 80 rows the relative error in the original local A response at x is at most
  1e-5. Use the Euclidean norm relative to the original response.
- In the 32 paired-city rows and the earlier 16 conflicting-target rows, the original
  A and B input columns are byte-identical and the relative error in the A matrix is at
  most 1e-5 on every row. Compare outer products of source-precision columns in FP64.
- For the earlier 16 different-subject and 16 different-relation rows the same matrix
  estimate has relative error above 0.1 in every row. Report the bound separately.

These are descriptive checks fixed for this analysis on already observed data. Also
report source-column equality, equality of the resulting FP32 layer after an A-only
addition to the base, how many elements differ numerically, and the maximum absolute
difference. No prediction of bitwise identity. The matched and unmatched groups
differ in multiple ways. No population inference or claim of uniqueness for other
layers, models or factor conventions.
