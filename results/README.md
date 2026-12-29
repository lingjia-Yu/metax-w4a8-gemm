# Results

- `historical/`: frozen copies of completed Issue #89 L2 audit files and
  historical evidence used for context recovery. Read-only; do not edit.
  `historical/provenance.json` records source paths and SHA-256 hashes.
- Future GPU runs write `benchmark_<mode>_<timestamp>.csv` and
  `gpu_correctness_<mode>.csv` here (gitignored by default) or to a path you pass
  via `--output`. Curate and review before committing any new result file.

Validity labels in historical files must be preserved:
`VALID`, `INVALID`, `NOT_MEASURED`, `L3_ONLY`, `NOT_COMPARABLE`.
