# Kernels

Unmodified kernel sources extracted from completed Issue #89 experiments.

- `common/`: original E7/Issue89 grouped/W13/grouping/moe_ops kernels and
  encoding header. Current build target.
- `w8a8/`, `int4_g32/`, `mixed_g32/`: format-specific indexes into the shared
  source plus notes on which kernel symbols implement each baseline.
- `historical/`: earlier E4/E5 experimental kernels kept for reference only.
  They are not built by default and have different harness assumptions.

Every file keeps its original implementation and source record; see
`results/historical/provenance.json` and `THIRD_PARTY_NOTICES.md`.
