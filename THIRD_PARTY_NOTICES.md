# Third-Party Notices and Provenance

Project license: **not yet chosen** (pending authorization/review). Nothing in
this repository grants an open-source license.

## Origin of extracted source code

All files under `kernels/common/` and `kernels/historical/` were copied
unmodified from internal Kernvane Issue #89 experiment directories on the team
server (completed experiments E4/E5/E7). They are internal research code, not
third-party open-source packages. Exact source paths and SHA-256 hashes are in
`results/historical/provenance.json`.

| Kit file | Original source path (server `/data/experiments/`) | Experiment |
|---|---|---|
| `kernels/common/grouped_moe.cu` | `issue89_c550_moe_engineering/kernels/grouped_moe.cu` | E7 |
| `kernels/common/w13.cu` | `issue89_c550_moe_engineering/kernels/w13.cu` | E7 |
| `kernels/common/grouping.cu` | `issue89_c550_moe_engineering/kernels/grouping.cu` | E7 |
| `kernels/common/moe_ops.cu` | `issue89_c550_moe_engineering/kernels/moe_ops.cu` | E7 |
| `kernels/common/legacy/common/mixed_encoding.cuh` | `issue89_c550_moe_engineering/kernels/legacy/common/mixed_encoding.cuh` | E7 |
| `kernels/common/mixed_encoding.cuh` | `issue89_c550_cooptimization/src/common/mixed_encoding.cuh` | E4 |
| `kernels/historical/*.cu` | `issue89_c550_scale_mma/kernels/`, `issue89_c550_cooptimization/src/{decode,dot}/` | E4/E5 |

Device code uses MACA runtime headers (`<mcr/mc_runtime.h>`, etc.) provided by
the MetaX MACA SDK and compiler builtins. **No MACA SDK headers, libraries,
binaries, or wheels are included in this repository**; they must be obtained
from the authorized environment.

## Numeric format specifications

E4M3FN and E2M1 numeric representations follow the team's validated L1 research
quantizers and the OCP MX/low-precision format conventions used internally. This
repository contains an independent pure-Python reference implementation written
for this handoff; no external library code was copied into `reference/`.

## Historical data

Files under `results/historical/` are frozen copies of internal experiment
reports/CSVs/JSON from Issue #89 (audit, E9A Continued, E7 accuracy, build
metadata, environment audit). They contain no model weights, no real activation
tensors, no credentials/SSH keys, and no third-party binaries. They may contain
internal server filesystem paths for traceability; authorization review is
required before any public release.

## Not included

- Model weights (full or expert slices)
- Real captured activation tensors
- API keys, SSH credentials, tokens, machine-specific shell configs
- MACA SDK / third-party binary libraries
- Unauthorized internal source outside Issue #89 experiment extracts

## Authorization status

Before creating a public repository or redistributing this package outside the
authorized team, review `GITHUB_PREPARATION.md` and obtain required internal
approval. The project-wide license remains undecided.
