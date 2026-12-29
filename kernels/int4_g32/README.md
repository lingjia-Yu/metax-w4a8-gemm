# Fixed INT4 G32 Kernels (B2)

Current baseline implementation lives in the shared source:
- `../common/grouped_moe.cu`:
  - `grouped_mixed_sdot4_reuse_kernel<MTILE, FIXED_TAG>` instantiated with
    `FIXED_TAG=0` via `launch_grouped_mixed_sdot4_reuse(..., fixed_tag=0, ...)`.
  - Uses `decode_chunk32_int4` (sign-extended INT4 via SWAR) and per-G32 E4M3
    scale decode; `gi = amax/(448*7)`.
  - W13 uses two sequential projection launches (Gate then Up) in current
    baseline; there is no W4A8 W13 dual-output kernel yet.
  - Down uses `N=2048, K=512, a_div=1`, `mtile=1` historically.
- `../common/mixed_encoding.cuh`: encoding ABI / decode helpers.

Constraints: G=32 hardcoded (`constexpr int G=32`), K%32==0, E_ALLOC=256 guard.
Packed layout: `data uint8 [E,N,K/2]`, `scales uint8 [E,N,K/32]` bit7=0,
`amax fp32 [E]`.

Historical context: `../historical/mixed_encoding` copies, E4/E5 fused decode
kernels under `../historical/`; old environment numbers are not directly
comparable to E9A/MACA3.10.3.5. B2 single-op W13/Down is historical NOT MEASURED;
see `docs/baseline_results.md`.
