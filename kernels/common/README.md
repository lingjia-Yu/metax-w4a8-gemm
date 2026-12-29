# Common / Original Kernel Sources

Files here are copied unmodified from completed Issue #89 experiments:

- `grouped_moe.cu` (E7) — W8A8 sdot4 reuse, Fixed/Mixed sdot4 reuse, W8A8 MMA,
  Mixed MMA and C launch wrappers. Includes `legacy/common/mixed_encoding.cuh`.
- `w13.cu` (E7) — W13 Gate+Up dual accumulator sdot4/MMA and split sdot4.
- `grouping.cu` (E7) — GPU histogram/prefix/gather/tile grouping metadata.
  Custom sorted_ids padding sentinel is `-1`.
- `moe_ops.cu` (E7) — activation INT8 quant, SiLU*Up, SiLU*Up+quant, weighted
  reduce / masked reduce.
- `mixed_encoding.cuh` (E4 canonical copy, identical to E7 legacy copy) —
  encoding ABI, E4M3 decode, unified LUT, host/device SWAR unpack helpers.
- `legacy/common/mixed_encoding.cuh` (E7 copy; kept so `grouped_moe.cu`'s
  original `#include "legacy/common/mixed_encoding.cuh"` works unmodified).

Build with `../../build.sh` (targets MACA 3.10.3.5; not run in handoff session).
These sources are not compiled/GPU-validated by the packaging session; see
`docs/known_issues.md` and `HANDOFF.md`.
