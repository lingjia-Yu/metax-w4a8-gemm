# Historical Experimental Kernels (Reference Only)

Copied from E4/E5 completed experiments for mechanism reference and future
experiments. **Not built by default**, and their harnesses assumed older
environments/ABIs; do not use them as current baseline without porting and
validation.

| File | Original experiment / role |
|---|---|
| `mma_v2.cu` | E5 MMA v2 (W8A8/Mixed, config/double-buffer exploration) |
| `scale_opt.cu` | E5 sdot scale decode/predecode ablation |
| `small_m_opt.cu` | E5 small-M specialization |
| `c3_opt.cu` | E5 C3 codebook decode/fused (optional accuracy path, not B3 default) |
| `decode_opt.cu` | E4 SWAR/LUT decoder optimization |
| `layout_opt.cu` | E4 packed layout comparison |
| `fused_predec.cu` | E4 fused predecode experiment |
| `mma_proto.cu` | E4 MMA prototype |

They expect `#include "legacy/common/mixed_encoding.cuh"`; `build.sh
--with-historical` adds `-Ikernels/common` so it resolves to
`kernels/common/legacy/common/mixed_encoding.cuh`. Even then, wrapper signatures
differ from current B1/B2/B3 and are unverified in this kit.

Original server paths are recorded in `../../results/historical/provenance.json`.
