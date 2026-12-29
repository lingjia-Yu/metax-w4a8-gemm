#!/usr/bin/env python3
"""GPU functional correctness harness (NOT executed in the CPU-only handoff).

Separates two error sources:
  1) quantization algorithm reconstruction error: weight QDQ vs original FP32
  2) kernel implementation error: kernel output vs exact quantized reference

Default mode uses the tiny CPU-generated sample fixture (fast functional gate).
Real mode is for authorized real Layer0 weights/activations on the server.
No result from this script is claimed as validated until it is actually run.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_TOL_REL = 0.5  # percent; configurable; B0 bf16 vs fp32 ref can be ~0.16%


def _metrics(ref_rows, got_rows):
    from reference import cosine_similarity, max_abs_diff, rel_l2_percent
    return (
        rel_l2_percent(ref_rows, got_rows),
        cosine_similarity(ref_rows, got_rows),
        max_abs_diff(ref_rows, got_rows),
    )


def _weight_quant_errors_sample(raw):
    from reference import (
        dequantize_fixed_int4_g32,
        dequantize_mixed_g32,
        quantize_fixed_int4_g32,
        quantize_mixed_g32,
        quantize_weight_int8_per_channel,
        rel_l2_percent,
    )
    out = {"w8a8": [], "fixed_int4_g32": [], "mixed_g32": []}
    G = int(raw["meta"]["G"])
    for name in ("gate", "up", "down"):
        for e in range(int(raw["meta"]["experts"])):
            W = raw["W"][name][e]
            q, s = quantize_weight_int8_per_channel(W)
            W8 = [[q[n][k] * s[n] for k in range(len(W[0]))] for n in range(len(W))]
            out["w8a8"].append(rel_l2_percent(W, W8))
            pf = quantize_fixed_int4_g32(W, G)
            out["fixed_int4_g32"].append(rel_l2_percent(W, dequantize_fixed_int4_g32(pf)))
            pm = quantize_mixed_g32(W, G)
            out["mixed_g32"].append(rel_l2_percent(W, dequantize_mixed_g32(pm)))
    return {k: (sum(v) / len(v) if v else 0.0) for k, v in out.items()}


def _packed_fixture_weight_to_device(packed_cpu, device, torch):
    return {
        "data": torch.tensor([list(r) for r in packed_cpu["data"]], dtype=torch.uint8, device=device),
        "scales": torch.tensor([list(r) for r in packed_cpu["scales"]], dtype=torch.uint8, device=device),
        "amax": torch.tensor([float(packed_cpu["amax"])], dtype=torch.float32, device=device),
    }


def _sample_case_reference(raw, qx, sx, tids, backend_key, shapes, qd, sd):
    """Pure CPU exact quantized reference for the tiny sample fixture."""
    from reference import (
        gemm_fixed_int4_quantized_reference,
        gemm_mixed_quantized_reference,
        gemm_w8a8_quantized_reference,
        quantize_fixed_int4_g32,
        quantize_mixed_g32,
        quantize_weight_int8_per_channel,
    )
    G = int(raw["meta"]["G"])
    Eraw = int(raw["meta"]["experts"])
    topk = int(raw["meta"]["topk"])
    M = len(qx)
    R = M * topk
    tids_cpu = tids.detach().to("cpu").tolist()
    qx_cpu = qx.detach().to("cpu").tolist()
    sx_cpu = sx.detach().to("cpu").tolist()
    qd_cpu = qd.detach().to("cpu").tolist()
    sd_cpu = sd.detach().to("cpu").tolist()

    # Build per-expert quantized weights for the requested backend from raw floats.
    cache = {}
    def get_weights(name, e):
        key = (name, e)
        if key in cache:
            return cache[key]
        W = raw["W"][name][e]
        if backend_key in ("b0", "b1"):
            q, s = quantize_weight_int8_per_channel(W)
            val = ("w8a8", q, s)
        elif backend_key == "b2":
            val = ("fixed", quantize_fixed_int4_g32(W, G))
        else:
            val = ("mixed", quantize_mixed_g32(W, G))
        cache[key] = val
        return val

    def gemm_row(kind, payload, row_q, row_s, name, e):
        if kind == "w8a8":
            _, q, s = payload
            return gemm_w8a8_quantized_reference([row_q], [row_s], q, s)[0]
        if kind == "fixed":
            return gemm_fixed_int4_quantized_reference([row_q], [row_s], payload)[0]
        return gemm_mixed_quantized_reference([row_q], [row_s], payload)[0]

    Yg, Yu, Yd = [], [], []
    for r in range(R):
        tok = r // topk
        slot = r % topk
        e = int(tids_cpu[tok][slot])
        if e < 0 or e >= Eraw:
            # kernels skip invalid expert assignments (sampler uses valid only)
            Yg.append([0.0] * shapes["N_gate"])
            Yu.append([0.0] * shapes["N_up"])
            Yd.append([0.0] * shapes["N_down"])
            continue
        kg, pg = get_weights("gate", e)
        ku, pu = get_weights("up", e)
        Yg.append(gemm_row(kg, pg, qx_cpu[tok], sx_cpu[tok], "gate", e))
        Yu.append(gemm_row(ku, pu, qx_cpu[tok], sx_cpu[tok], "up", e))
        kd, pd = get_weights("down", e)
        Yd.append(gemm_row(kd, pd, qd_cpu[r], sd_cpu[r], "down", e))
    return Yg, Yu, Yd


def _real_torch_reference(backend_key, bank, qA, sA, tids_flat, projection, shapes, device, torch):
    """FP32 torch reference using exact quantized weights/activation codes."""
    M = int(qA.shape[0])
    R = int(tids_flat.numel())
    topk = int(shapes["topk"])
    # Decode selected projection weights once per active expert lazily.
    cache = {}
    e4_tbl = None
    if backend_key in ("b2", "b3"):
        from reference import E4M3_TABLE
        e4_tbl = torch.tensor(E4M3_TABLE, dtype=torch.float32, device=device)
        lut = torch.tensor([(-8 + i) if i < 8 else (i - 16) for i in range(16)] +
                           [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
                           dtype=torch.float32, device=device)

    def dequant(name, e):
        key = (name, e)
        if key in cache:
            return cache[key]
        b = bank[name]
        if backend_key in ("b0", "b1"):
            W = b["codes"][e].float() * b["scale"][e].float().unsqueeze(1)
        else:
            G = 32
            data = b["data"][e]  # [N, K/2]
            lo = (data & 0x0F).to(torch.int64)
            hi = ((data >> 4) & 0x0F).to(torch.int64)
            codes = torch.stack([lo, hi], dim=-1).reshape(data.shape[0], -1)
            sc = b["scales"][e].to(torch.int64)
            if backend_key == "b2":
                q = (codes - 16) * (codes >= 8) + codes * (codes < 8)
                q = q.to(torch.float32)
                e4 = e4_tbl[sc & 0x7F]  # [N, ng]
                gi = float(b["amax"][e].item()) / (448.0 * 7.0)
                eff = e4 * gi
            else:
                tag = (sc >> 7) & 1
                code7 = sc & 0x7F
                e4 = e4_tbl[code7]
                gi = float(b["amax"][e].item()) / (448.0 * 7.0)
                gf = float(b["amax"][e].item()) / (448.0 * 6.0)
                eff = torch.where(tag == 1, e4 * gf * 0.5, e4 * gi)
                idx = (tag.unsqueeze(-1) << 4) | codes.reshape(data.shape[0], -1, G)
                # lut sign layout: index 0..15 INT4, 16..31 unified E2M1
                int4_tbl = torch.tensor([(-16 + i if i >= 8 else i) for i in range(16)],
                                        dtype=torch.float32, device=device)
                fp4_tbl = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
                                       dtype=torch.float32, device=device)
                q = torch.where(tag.unsqueeze(-1) == 1,
                                fp4_tbl[codes.reshape(data.shape[0], -1, G)], 
                                int4_tbl[codes.reshape(data.shape[0], -1, G)])
                q = q.reshape(data.shape[0], -1)
            eff_exp = eff.repeat_interleave(G, dim=1)
            W = q * eff_exp
        cache[key] = W
        return W

    out_dim = (shapes["N_gate"] + shapes["N_up"]) if projection == "w13" else shapes["N_down"]
    Y = torch.zeros((R, out_dim), dtype=torch.float32, device=device)
    for r in range(R):
        e = int(tids_flat[r].item())
        if e < 0 or e >= 256:
            continue
        tok = r // topk
        if projection == "w13":
            Wg = dequant("gate", e)
            Wu = dequant("up", e)
            row = qA[tok].float()
            yg = (row @ Wg.T) * float(sA[tok].item())
            yu = (row @ Wu.T) * float(sA[tok].item())
            Y[r, : shapes["N_gate"]] = yg
            Y[r, shapes["N_gate"] :] = yu
        else:
            Wd = dequant("down", e)
            Y[r] = (qA[r].float() @ Wd.T) * float(sA[r].item())
    return Y.detach().to("cpu").tolist()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["sample", "real"], default="sample")
    ap.add_argument("--config", default="")
    ap.add_argument("--data-root", default=os.environ.get("KIT_DATA_ROOT", ""))
    ap.add_argument("--backends", default="b1,b2,b3")
    ap.add_argument("--projections", default="w13,down")
    ap.add_argument("--M", type=int, default=4)
    ap.add_argument("--tolerance-rel-percent", type=float, default=DEFAULT_TOL_REL)
    ap.add_argument("--output", default="")
    args = ap.parse_args()

    import torch
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import backend as bk

    torch.set_grad_enabled(False)
    cfg_path = args.config
    if not cfg_path:
        cfg_path = str(ROOT / ("data/configs/sample.json" if args.mode == "sample" else "data/configs/real.example.json"))
    cfg = json.loads(Path(cfg_path).read_text())
    shapes = bk.load_shapes(args.mode, cfg)
    device = "cuda"
    backends = [b.strip().lower() for b in args.backends.split(",") if b.strip()]
    projections = [p.strip().lower() for p in args.projections.split(",") if p.strip()]

    libs = bk.NativeLibs() if any(b != "b0" for b in backends) else None
    provider = (bk.SampleProvider("sample", cfg, 20261229, device, shapes)
                if args.mode == "sample"
                else bk.RealProvider("real", cfg, 20261229, device, shapes, data_root=args.data_root or None))
    act = provider.activations(int(args.M))
    X, tids, tw = act["X"], act["tids"], act["tw"]
    topk = int(tids.shape[1])
    R = int(tids.numel())
    qx, sx = bk.quant_activation_torch(X)
    if "qd" in act and act["qd"] is not None:
        qd, sd = act["qd"], act["sd"]
    else:
        w8bank = provider.load_w8a8()
        qd, sd = bk.derive_down_inputs_native(libs, w8bank, X, tids, device)

    quant_errors = _weight_quant_errors_sample(provider.raw) if args.mode == "sample" else {}
    rows = []
    for b in backends:
        obj = bk.BACKEND_CLASSES[b](shapes, libs=libs)
        obj.load_weights(provider)
        bank = provider.load_w8a8() if b in ("b0", "b1") else provider.load_packed(obj.fmt_key if b in ("b2", "b3") else "fixed_int4_g32")
        quant_key = {"b0": "w8a8", "b1": "w8a8", "b2": "fixed_int4_g32", "b3": "mixed_g32"}[b]
        for projection in projections:
            try:
                if projection == "w13":
                    meta = obj.prepare_w13(tids)
                    out_g = torch.empty((R, shapes["N_gate"]), dtype=torch.float32, device=device)
                    out_u = torch.empty((R, shapes["N_up"]), dtype=torch.float32, device=device)
                    if b == "b0":
                        obj._w13_out = torch.empty((R, shapes["N_gate"] + shapes["N_up"]),
                                                   dtype=torch.bfloat16, device=device)
                        obj._ensure_tw(R, device)
                    obj.run_w13(qx, sx, out_g, out_u, meta)
                    torch.cuda.synchronize()
                    got = obj._w13_out.float() if b == "b0" else torch.cat([out_g, out_u], dim=1)
                    if args.mode == "sample":
                        ref_g, ref_u, _ = _sample_case_reference(provider.raw, qx, sx, tids, b, shapes, qd, sd)
                        ref = [g + u for g, u in zip(ref_g, ref_u)]
                    else:
                        ref = _real_torch_reference(b, bank, qx, sx, tids.reshape(-1), "w13", shapes, device, torch)
                else:
                    meta = obj.prepare_down(tids)
                    out = torch.empty((R, shapes["N_down"]), dtype=torch.float32, device=device)
                    if b == "b0":
                        obj._down_out = torch.empty((R, shapes["N_down"]), dtype=torch.bfloat16, device=device)
                        obj._ensure_tw(R, device)
                    obj.run_down(qd, sd, out, meta)
                    torch.cuda.synchronize()
                    got = obj._down_out.float() if b == "b0" else out
                    if args.mode == "sample":
                        _, _, ref = _sample_case_reference(provider.raw, qx, sx, tids, b, shapes, qd, sd)
                    else:
                        ref = _real_torch_reference(b, bank, qd, sd, tids.reshape(-1), "down", shapes, device, torch)
                got_list = got.detach().to("cpu").tolist()
                rel, cos, max_abs = _metrics(ref, got_list)
                finite = bool(torch.isfinite(got.float()).all().item())
                status = "PASS" if finite and rel <= args.tolerance_rel_percent else "FAIL"
                rows.append({
                    "mode": args.mode, "M": int(X.shape[0]), "R": R, "projection": projection,
                    "backend": obj.name, "output_dtype": obj.output_dtype,
                    "kernel_rel_l2_vs_quant_ref_percent": rel,
                    "kernel_cosine": cos, "kernel_max_abs": max_abs, "finite": finite,
                    "weight_quant_reconstruction_rel_l2_percent": quant_errors.get(quant_key, ""),
                    "tolerance_rel_percent": args.tolerance_rel_percent,
                    "status": status,
                    "note": "GPU functional check; run on C550 before claiming validation",
                })
                print(f"[{status}] {projection} {obj.name}: rel={rel:.4f}% cos={cos:.7f} max_abs={max_abs:.6f} finite={finite}")
            except Exception as exc:
                rows.append({
                    "mode": args.mode, "M": int(X.shape[0]), "R": R, "projection": projection,
                    "backend": obj.name, "output_dtype": obj.output_dtype,
                    "kernel_rel_l2_vs_quant_ref_percent": "", "kernel_cosine": "",
                    "kernel_max_abs": "", "finite": False,
                    "weight_quant_reconstruction_rel_l2_percent": quant_errors.get(quant_key, ""),
                    "tolerance_rel_percent": args.tolerance_rel_percent,
                    "status": "ERROR", "note": f"ERROR: {exc}",
                })
                print(f"[ERROR] {projection} {obj.name}: {exc}", file=sys.stderr)

    out_csv = Path(args.output) if args.output else (ROOT / f"results/gpu_correctness_{args.mode}.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "mode", "M", "R", "projection", "backend", "output_dtype",
        "kernel_rel_l2_vs_quant_ref_percent", "kernel_cosine", "kernel_max_abs", "finite",
        "weight_quant_reconstruction_rel_l2_percent", "tolerance_rel_percent", "status", "note",
    ]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"wrote {out_csv} rows={len(rows)}")
    return 0 if all(r["status"] == "PASS" for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
