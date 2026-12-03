# Interrupted two-rank rollback

Six live ROME inputs passed all four scenarios (24/24). A separate read-back reassembled the two published shards in row order. All six layers matched the complete serial reference byte for byte. See [summary.json](summary.json).

All three ROME edits at each storage precision entered the follow-on, including edits whose exact-phrase retrieval failed. Each cell had its own empty directory. The case JSON links by SHA-256 to its serial GPU row, the stored correction packet and factor inputs, and records editor scores from that row.

Two CPU Gloo ranks on the same Mac restored one changed GPT-2 layer, divided at its row midpoint. They consumed the saved MPS inverse prediction and the corresponding rows of the serialized GPU correction. The fixture loader verified the serial edited-state binding and correction hashes. Each rank checked its restored shard bytes against the serial reference. An independent reader loaded the published manifest once per read and checked both immutable shard files named by that manifest. Publication uses an atomic file replacement on a shared POSIX filesystem. This experiment exercises process exits while the machine and filesystem stay online.

1. Rank 0 prepared its shard. Rank 1 exited before preparing its shard. The reader continued to see both old shards.
2. Two new workers retried. Both prepared their immutable shards and rank 0 published generation 1. Rank 0 exited before acknowledging the commit. The reader observed the old and then the new generation.
3. Two new workers retried the same transaction. Both recognized the published result and returned successfully.
4. Two new workers presented the old predecessor with a different transaction identity. Both rejected it and the published generation remained readable.

Each observation includes process return codes, ordered distinct generations sampled and the complete final manifest. To reproduce a case, retain the serial runner's local `work/` artifacts. From the repository root use a new store and output path:

```sh
.venv/bin/python -I scripts/live_precision_two_rank.py \
  --serial-row results/20261202_live_precision/bfloat16/rome-novel-1/row.json \
  --store work/new-bf16-rome-1-store --out work/new-bf16-rome-1.json
```

The `--synthetic` option in place of `--serial-row ...` exercises the same fault sequence on a generated fixture. The single-host read and commit checks cover the storage transaction. Distributed optimization, multi-host storage faults, multi-GPU inference and cross-topology numerical agreement would require different runs.
