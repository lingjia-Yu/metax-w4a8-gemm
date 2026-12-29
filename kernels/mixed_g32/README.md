# Mixed INT4/E2M1 G32 Kernels (B3)

Current baseline implementation lives in the shared source:
- `../common/grouped_moe.cu`:
  - `grouped_mixed_sdot4_reuse_kernel<MTILE, FIXED_TAG>` instantiated with
    `FIXED_TAG=-1` via `launch_grouped_mixed_sdot4_reuse(..., fixed_tag=-1, ...)`.
  - `decode_word_swar` / `decode_chunk32_swar` decode both INT4 and E2M1 then
    branchlessly select by format tag; per-G32 scale `block_scale_mixed` uses
    `gi = amax/(448*7)`, `gf = amax/(448*6)`, tag1 effective scale
    `gf * e4m3 * 0.5`.
  - `grouped_mma_mixed_kernel` exists in source with configs 0–3 but is not used
    by E7/E9A default path (E9A default `run_quant_e7` uses sdot4); it is
    unmeasured in L2 single-op.
- `../common/mixed_encoding.cuh`: unified LUT, E4M3 decode, SWAR INT4 unpack.

Constraints: G=32 hardcoded; packed scale byte bit7 = format tag (0 INT4,
1 E2M1), bits6:0 E4M3; `data uint8 [E,N,K/2]`, `scales uint8 [E,N,K/32]`,
`amax fp32 [E]`. **G16 is not supported by the current grouped kernel.**

Historical negative results: E4/E5 decode/scale ablations; Mixed is currently
slower than W8A8 in E9A pipeline and does not prove speed advantage. Do not
repeat register/constant LUT or old filter paths; see
`docs/optimization_history.md` and `docs/known_issues.md`.
