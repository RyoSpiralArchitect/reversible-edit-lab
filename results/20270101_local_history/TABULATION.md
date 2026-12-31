# Git identifier validation in the offline export

The first export stopped before scoring any observation. The source protocol matched. The registered stage reader mistakenly required SHA-256 length for this repository's 40-character Git commit names. All five commit names were 40 lowercase hex characters. No fits, writes or readouts were repeated.

The registered scorer remains byte-identical. Use `scripts/tabulate_local_history.py`. Its single-threaded adapter limits the 40-hex predicate to the two Git-only checks in `stages()`. Stage file digests are still compared to their actual SHA-256 values. The original 64-character check is restored before validating any inputs, factor receipts or weight states. The model-free regression and the full-history check verify both conventions. No numeric calculation, contrast or threshold changed.
