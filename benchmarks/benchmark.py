#!/usr/bin/env python3
"""Unified L2 W13 / Down GEMM benchmark harness (for MetaX C550 GPU runs).

Timing scope (fixed for all backends):
  - GPU event kernel-only timing around the logical projection callable.
  - Weight loading, activation preprocessing, grouping/metadata construction,
    and output-buffer allocation happen BEFORE timing.
  - W13 logical op includes all GPU launches needed to compute Gate+Up output.
  - Down logical op includes the single Down/W2 grouped GEMM launch.
  - Output buffers are reused across repetitions.
  - Each row records output dtype; B0 is bfloat16, custom backends are float32.

This script was static/syntax checked only in the handoff session; GPU runs
must be performed and reviewed separately.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]


def _load_config(mode: str, path: str) -> dict:
    if path:
        p = Path(path)
    elif mode == "synthetic":
        p = ROOT / "data/configs/synthetic.json"
    elif mode == "sample":
        p = ROOT / "data/configs/sample.json"
    elif mode == "real":
        p = ROOT / "data/configs/real.example.json"
    else:
        raise ValueError(mode)
    if not p.is_file():
        raise FileNotFoundError(p)
    return json.loads(p.read_text())


def _resolve_ms(arg: str, cfg: dict, mode: str):
    if arg:
        return [int(x) for x in arg.split(",") if x.strip()]
    if mode == "sample":
        return [1, 2, 4]
    return list(cfg.get("ms", DEFAULT_MS))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["synthetic", "sample", "real"], default="synthetic")
    ap.add_argument("--config", default="")
    ap.add_argument("--data-root", default=os.environ.get("KIT_DATA_ROOT", ""))
    ap.add_argument("--backends", default="b0,b1,b2,b3", help="comma list of b0,b1,b2,b3")
    ap.add_argument("--projections", default="w13,down", help="comma list of w13,down")
    ap.add_argument("--ms", default="", help="comma list; default 1..1024 (synthetic/real)")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=0, help="0 = auto (30/20/10 by M)")
    ap.add_argument("--warmup", type=int, default=0, help="0 = auto")
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--synthetic-experts", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output", default="")
    ap.add_argument("--allow-fast-path", action="store_true",
                    help="do NOT disable Kernvane C550 fast decode ops (not recommended for B0 attribution)")
    ap.add_argument("--dry-run", action="store_true", help="validate plan and exit without importing torch/GPU")
    args = ap.parse_args()

    cfg = _load_config(args.mode, args.config)
    ms = _resolve_ms(args.ms, cfg, args.mode)
    backends = [b.strip().lower() for b in args.backends.split(",") if b.strip()]
    projections = [p.strip().lower() for p in args.projections.split(",") if p.strip()]
    for b in backends:
        if b not in ("b0", "b1", "b2", "b3"):
            raise SystemExit(f"unknown backend {b}")
    for p in projections:
        if p not in ("w13", "down"):
            raise SystemExit(f"unknown projection {p}")

    if args.mode == "sample":
        cfg = dict(cfg)
        cfg["output_file"] = cfg.get("output_file", "data/generated/sample_data.json")

    plan = {
        "mode": args.mode,
        "config": args.config or "default",
        "seed": args.seed,
        "backends": backends,
        "projections": projections,
        "ms": ms,
        "rounds": args.rounds,
        "reps": args.reps or "auto",
        "device": args.device,
        "fast_path_disabled": not args.allow_fast_path,
        "timing_scope": "gpu_event_kernel_only; metadata/grouping/weight_load/input_prep excluded; output buffers reused",
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    # Disable the Kernvane C550 fast W8A8 fast-path before torch/vllm import so
    # B0 measures pure mctlassEx FusedMoeGEMM (known M=1 W13 attribution issue).
    if not args.allow_fast_path:
        os.environ["KERNVANE_C550_FAST_DECODE_OPS"] = "0"
        os.environ["KERNVANE_C550_FAST_MOE_W8A8_W13"] = "0"

    import torch

    sys.path.insert(0, str(ROOT / "benchmarks"))
    import backend as bk  # noqa: E402

    torch.set_grad_enabled(False)
    device = args.device
    shapes = bk.load_shapes(args.mode, cfg)

    # Provider setup
    if args.mode == "synthetic":
        cfg2 = dict(cfg)
        cfg2["experts"] = args.synthetic_experts
        provider = bk.SyntheticProvider(args.mode, cfg2, args.seed, device, shapes)
    elif args.mode == "sample":
        provider = bk.SampleProvider(args.mode, cfg, args.seed, device, shapes)
    else:
        provider = bk.RealProvider(args.mode, cfg, args.seed, device, shapes, data_root=args.data_root or None)

    libs = None
    if any(b != "b0" for b in backends):
        try:
            libs = bk.NativeLibs()
        except Exception as exc:
            print(f"WARNING: custom native libs unavailable ({exc}); custom backends will fail if selected.", file=sys.stderr)

    created_backends = {}
    for b in backends:
        cls = bk.BACKEND_CLASSES[b]
        obj = cls(shapes, libs=libs)
        obj.load_weights(provider)
        created_backends[b] = obj

    rows: List[Dict[str, object]] = []
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = Path(args.output) if args.output else (ROOT / f"results/benchmark_{args.mode}_{timestamp}.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for M in ms:
            act = provider.activations(M)
            X = act["X"]
            tids = act["tids"].contiguous()
            tw = act["tw"].contiguous()
            R = int(tids.numel())
            topk = int(tids.shape[1])
            active_experts = int(tids.reshape(-1).unique().numel())
            qx, sx = bk.quant_activation_torch(X)

            if "down" in projections:
                if "qd" in act and act["qd"] is not None:
                    qd, sd = act["qd"], act["sd"]
                else:
                    if libs is None:
                        raise RuntimeError("Down real input derivation requires custom W8A8 libs (./build.sh)")
                    w8bank = provider.load_w8a8()
                    qd, sd = bk.derive_down_inputs_native(libs, w8bank, X, tids, device)
            else:
                qd = sd = None

            for projection in projections:
                if projection == "w13":
                    qA, sA = qx, sx
                    out_rows = R
                    N_gate = int(shapes["N_gate"])
                    N_up = int(shapes["N_up"])
                    K = int(shapes["K_w13"])
                    N_logical = N_gate + N_up
                    out_g = torch.empty((out_rows, N_gate), dtype=torch.float32, device=device)
                    out_u = torch.empty((out_rows, N_up), dtype=torch.float32, device=device)
                else:
                    qA, sA = qd, sd
                    out_rows = R
                    N_down = int(shapes["N_down"])
                    K = int(shapes["K_down"])
                    N_logical = N_down
                    out = torch.empty((out_rows, N_down), dtype=torch.float32, device=device)

                for b in backends:
                    obj = created_backends[b]
                    try:
                        if projection == "w13":
                            meta = obj.prepare_w13(tids)
                            if b == "b0":
                                obj._w13_out = torch.empty((R, N_gate + N_up), dtype=torch.bfloat16, device=device)
                                obj._ensure_tw(R, device)
                            fn = lambda: obj.run_w13(qA, sA, out_g, out_u, meta)
                        else:
                            meta = obj.prepare_down(tids)
                            if b == "b0":
                                obj._down_out = torch.empty((R, N_down), dtype=torch.bfloat16, device=device)
                                obj._ensure_tw(R, device)
                            fn = lambda: obj.run_down(qA, sA, out, meta)

                        reps = args.reps or (30 if M <= 8 else (20 if M <= 32 else 10))
                        warmup = args.warmup or max(3, min(reps, 10))
                        timing = bk.time_callable(fn, warmup=warmup, rounds=args.rounds, reps=reps)
                        # finite check after timing
                        if projection == "w13":
                            check_tensor = obj._w13_out if b == "b0" else torch.cat([out_g, out_u], dim=1)
                        else:
                            check_tensor = obj._down_out if b == "b0" else out
                        finite = bool(torch.isfinite(check_tensor.float()).all().item())

                        meta_stats = meta.get("stats", {}) if isinstance(meta, dict) else {}
                        inv = meta.get("inv", {}) if isinstance(meta, dict) else {}
                        row = {
                            "mode": args.mode,
                            "seed": args.seed,
                            "M": M,
                            "R": R,
                            "projection": "W13_gate_up" if projection == "w13" else "Down",
                            "backend": obj.name,
                            "backend_key": b,
                            "K": K,
                            "N": N_logical,
                            "topk": topk,
                            "active_experts": active_experts,
                            "output_dtype": obj.output_dtype,
                            "median_ms": timing["median_ms"],
                            "mean_ms": timing["mean_ms"],
                            "std_ms": timing["std_ms"],
                            "cv_percent": timing["cv_percent"],
                            "p95_ms": timing["p95_ms"],
                            "raw_rounds_ms": json.dumps(timing["raw_rounds_ms"]),
                            "finite": finite,
                            "rounds": args.rounds,
                            "reps": reps,
                            "warmup": warmup,
                            "custom_num_tiles": meta_stats.get("num_tiles", ""),
                            "custom_padded_rows": meta_stats.get("padded_rows", ""),
                            "custom_padding_ratio": meta_stats.get("padding_ratio", ""),
                            "official_ntp": inv.get("ntp", ""),
                            "official_pad_values": json.dumps(inv.get("pad_values", [])) if inv else "",
                            "fast_path_disabled": not args.allow_fast_path,
                            "timing_scope": "gpu_event_kernel_only; metadata/grouping/weight_load/input_prep excluded; output buffers reused",
                            "note": obj.note,
                        }
                        rows.append(row)
                        print(f"[{args.mode}] M={M} R={R} {projection} {obj.name}: median={timing['median_ms']:.5f} ms finite={finite}", flush=True)
                    except Exception as exc:
                        rows.append({
                            "mode": args.mode, "seed": args.seed, "M": M, "R": R,
                            "projection": "W13_gate_up" if projection == "w13" else "Down",
                            "backend": obj.name, "backend_key": b, "K": K, "N": N_logical,
                            "topk": topk, "active_experts": active_experts,
                            "output_dtype": obj.output_dtype, "median_ms": "",
                            "mean_ms": "", "std_ms": "", "cv_percent": "", "p95_ms": "",
                            "raw_rounds_ms": "", "finite": False, "rounds": args.rounds,
                            "reps": "", "warmup": "", "custom_num_tiles": "",
                            "custom_padded_rows": "", "custom_padding_ratio": "",
                            "official_ntp": "", "official_pad_values": "",
                            "fast_path_disabled": not args.allow_fast_path,
                            "timing_scope": "error", "note": f"ERROR: {exc}",
                        })
                        print(f"ERROR M={M} {projection} {obj.name}: {exc}", file=sys.stderr, flush=True)

    # Add ratio vs B0 per (M, projection) where both succeeded.
    b0_lookup = {
        (r["M"], r["projection"]): r["median_ms"]
        for r in rows if r["backend_key"] == "b0" and isinstance(r["median_ms"], (int, float)) and r["median_ms"] > 0
    }
    for r in rows:
        base = b0_lookup.get((r["M"], r["projection"]))
        med = r["median_ms"]
        if isinstance(med, (int, float)) and isinstance(base, (int, float)):
            r["speedup_vs_B0"] = float(base) / float(med)
        else:
            r["speedup_vs_B0"] = ""

    fieldnames = [
        "mode", "seed", "M", "R", "projection", "backend", "backend_key", "K", "N", "topk",
        "active_experts", "output_dtype", "median_ms", "mean_ms", "std_ms", "cv_percent",
        "p95_ms", "raw_rounds_ms", "finite", "rounds", "reps", "warmup", "speedup_vs_B0",
        "custom_num_tiles", "custom_padded_rows", "custom_padding_ratio", "official_ntp",
        "official_pad_values", "fast_path_disabled", "timing_scope", "note",
    ]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})
    print(f"wrote {out_csv} rows={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
