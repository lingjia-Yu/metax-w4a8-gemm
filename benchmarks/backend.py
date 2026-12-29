"""Backends and data providers for the Issue #89 L2 GEMM benchmark harness.

This module is used only by GPU runs. It has been syntax/static checked in the
CPU-only handoff session and has NOT been executed on MetaX C550 here.
"""

from __future__ import annotations

import ctypes
import glob
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

E_ALLOC = 256
TARGET_SHAPES = {
    "K_w13": 2048,
    "N_gate": 512,
    "N_up": 512,
    "K_down": 512,
    "N_down": 2048,
    "topk": 8,
}
PROJS = {"gate": (512, 2048), "up": (512, 2048), "down": (2048, 512)}


def _build_dir() -> Path:
    return Path(os.environ.get("KIT_BUILD_DIR", str(ROOT / "build"))).resolve()


def _find_so(name: str) -> Path:
    b = _build_dir()
    files = sorted(b.glob(f"libw4a8_{name}_*.so"))
    if not files:
        legacy = b / f"libw4a8_{name}.so"
        if legacy.is_file():
            return legacy
        raise FileNotFoundError(
            f"built library for '{name}' not found under {b}; run ./build.sh with MACA 3.10.3.5"
        )
    return files[-1]


def quant_activation_torch(X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric INT8 quantization identical in math to quant_native."""
    amax = X.abs().amax(dim=1, keepdim=True)
    scale = amax / 127.0
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.clamp(torch.round(X / safe), -127.0, 127.0)
    q = torch.where(scale > 0, q, torch.zeros_like(q)).to(torch.int8).contiguous()
    return q, scale.squeeze(1).to(torch.float32).contiguous()


def build_custom_tiles(topk_ids_flat: torch.Tensor, num_experts: int, tile: int,
                       device) -> Tuple[torch.Tensor, torch.Tensor, int, Dict[str, int]]:
    """Build E7-style custom grouping metadata: sorted_ids padding sentinel = -1."""
    ids = topk_ids_flat.detach().to("cpu").reshape(-1).tolist()
    by_expert: Dict[int, List[int]] = {}
    for r, e in enumerate(ids):
        e = int(e)
        if e < 0 or e >= num_experts:
            raise ValueError(f"illegal routing expert id {e} for E={num_experts}")
        by_expert.setdefault(e, []).append(r)
    eids: List[int] = []
    sids: List[int] = []
    padded = 0
    for e in sorted(by_expert):
        rows = by_expert[e]
        for i in range(0, len(rows), tile):
            ch = rows[i : i + tile]
            eids.append(e)
            sids.extend(ch + [-1] * (tile - len(ch)))
            padded += tile
    if not eids:
        raise ValueError("empty routing plan")
    eids_t = torch.tensor(eids, dtype=torch.int32, device=device).contiguous()
    sids_t = torch.tensor(sids, dtype=torch.int32, device=device).contiguous()
    stats = {
        "R": len(ids),
        "active_experts": len(by_expert),
        "num_tiles": len(eids),
        "tile": int(tile),
        "padded_rows": padded,
        "padding_ratio": float((padded - len(ids)) / max(padded, 1)),
    }
    return eids_t, sids_t, len(eids), stats


def build_official_metadata(topk_ids: torch.Tensor, device):
    """Official MCTLASS metadata: token padding sentinel = R (never -1)."""
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    tids = topk_ids.to(device=device, dtype=torch.int32).contiguous()
    sids, eids, ntp = moe_align_block_size(tids, 16, E_ALLOC, ignore_invalid_experts=True)
    R = int(tids.numel())
    s = sids.detach().to("cpu")
    e = eids.detach().to("cpu")
    n = int(ntp.detach().to("cpu").reshape(-1)[0].item())
    valid = s[s < R]
    if int(valid.numel()) != R or int(valid.unique().numel()) != R:
        raise RuntimeError("official metadata coverage check failed")
    if int(valid.min()) < 0 or int(valid.max()) != R - 1:
        raise RuntimeError("official metadata valid range check failed")
    pad_vals = sorted(set(s[s >= R].tolist()))
    if not pad_vals or pad_vals[0] != R:
        raise RuntimeError(f"official padding sentinel mismatch: {pad_vals[:5]}")
    proc = e[: n // 16]
    if proc.numel() and (int(proc.min()) < 0 or int(proc.max()) >= E_ALLOC):
        raise RuntimeError("official processed expert id out of range")
    return sids.contiguous(), eids.contiguous(), ntp.contiguous(), {
        "R": R, "ntp": n, "pad_values": pad_vals[:8],
    }


class NativeLibs:
    """ctypes bindings for the extracted E7/Issue89 kernels (built by ./build.sh)."""

    def __init__(self):
        vp, ci = ctypes.c_void_p, ctypes.c_int
        self.grouped = ctypes.CDLL(str(_find_so("grouped")))
        self.w13 = ctypes.CDLL(str(_find_so("w13")))
        g = self.grouped
        g.launch_grouped_w8a8_sdot4_reuse.argtypes = [vp] * 5 + [vp, vp, ci, ci, ci, ci, ci, ci, ci, vp, vp, ci, vp]
        g.launch_grouped_w8a8_sdot4_reuse.restype = ci
        g.launch_grouped_mixed_sdot4_reuse.argtypes = [vp] * 6 + [vp, vp, ci, ci, ci, ci, ci, ci, ci, ci, vp, vp, ci, vp]
        g.launch_grouped_mixed_sdot4_reuse.restype = ci
        g.launch_grouped_mma_w8a8.argtypes = [vp] * 5 + [vp, vp, ci, ci, ci, ci, ci, ci, ci, vp, vp, ci, vp]
        g.launch_grouped_mma_w8a8.restype = ci
        g.launch_grouped_mma_mixed.argtypes = [vp] * 6 + [vp, vp, ci, ci, ci, ci, ci, ci, ci, vp, vp, ci, vp]
        g.launch_grouped_mma_mixed.restype = ci
        w = self.w13
        sig = [vp] * 10 + [ci] * 7 + [vp]
        w.launch_grouped_w13_w8a8_sdot4.argtypes = sig
        w.launch_grouped_w13_w8a8_sdot4.restype = ci
        w.launch_grouped_w13_w8a8_mma.argtypes = sig
        w.launch_grouped_w13_w8a8_mma.restype = ci

    def w13_sdot4(self, A, sx, gate, up, eids, sids, grid, mtile, a_div, out_g, out_u):
        rc = self.w13.launch_grouped_w13_w8a8_sdot4(
            gate["codes"].data_ptr(), gate["scale"].data_ptr(),
            up["codes"].data_ptr(), up["scale"].data_ptr(),
            A.data_ptr(), sx.data_ptr(), out_g.data_ptr(), out_u.data_ptr(),
            sids.data_ptr(), eids.data_ptr(),
            int(gate["codes"].shape[1]), int(gate["codes"].shape[2]), E_ALLOC,
            int(grid), int(mtile), int(a_div), 0,
            int(torch.cuda.current_stream().cuda_stream),
        )
        if rc != 0:
            raise RuntimeError(f"launch_grouped_w13_w8a8_sdot4 rc={rc}")

    def down_w8_sdot4(self, A, sx, B, bs, eids, sids, grid, mtile, a_div, out):
        N = int(B.shape[1])
        K = int(B.shape[2])
        rc = self.grouped.launch_grouped_w8a8_sdot4_reuse(
            B.data_ptr(), bs.data_ptr(), A.data_ptr(), sx.data_ptr(), out.data_ptr(),
            sids.data_ptr(), eids.data_ptr(), N, K, E_ALLOC,
            int(grid), int(mtile), int(a_div), 0, 0, 0, 1,
            int(torch.cuda.current_stream().cuda_stream),
        )
        if rc != 0:
            raise RuntimeError(f"launch_grouped_w8a8_sdot4_reuse rc={rc}")

    def mixed_sdot4(self, A, sx, bank, eids, sids, grid, mtile, fixed_tag, a_div, out):
        N = int(bank["data"].shape[1])
        K = int(bank["data"].shape[2]) * 2
        rc = self.grouped.launch_grouped_mixed_sdot4_reuse(
            bank["data"].data_ptr(), bank["scales"].data_ptr(), bank["amax"].data_ptr(),
            A.data_ptr(), sx.data_ptr(), out.data_ptr(),
            sids.data_ptr(), eids.data_ptr(), N, K, E_ALLOC,
            int(grid), int(mtile), int(fixed_tag), int(a_div), 0, 0, 0, 1,
            int(torch.cuda.current_stream().cuda_stream),
        )
        if rc != 0:
            raise RuntimeError(f"launch_grouped_mixed_sdot4_reuse rc={rc}")


def derive_down_inputs_native(libs: NativeLibs, w8_bank: Dict[str, dict], X, tids, device):
    """W13 W8A8 native GEMM + SiLU*Up + per-row INT8 quantization for Down input."""
    M = int(X.shape[0])
    qx, sx = quant_activation_torch(X)
    mtile = 1 if M <= 1 else (2 if M <= 8 else 4)
    eids, sids, grid, _ = build_custom_tiles(tids.reshape(-1), E_ALLOC, mtile, device)
    R = int(tids.numel())
    N_gate = int(w8_bank["gate"]["codes"].shape[1])
    out_g = torch.empty((R, N_gate), dtype=torch.float32, device=device)
    out_u = torch.empty((R, N_gate), dtype=torch.float32, device=device)
    libs.w13_sdot4(qx, sx, w8_bank["gate"], w8_bank["up"], eids, sids, grid, mtile, 8, out_g, out_u)
    d = (F.silu(out_g) * out_u).contiguous()
    qd, sd = quant_activation_torch(d)
    torch.cuda.synchronize()
    return qd, sd


class BaseBackend:
    name = "base"
    output_dtype = "float32"
    note = ""

    def __init__(self, shapes: Dict[str, int], libs: Optional[NativeLibs] = None):
        self.shapes = shapes
        self.libs = libs

    def load_weights(self, provider):
        raise NotImplementedError

    def prepare_w13(self, tids):
        raise NotImplementedError

    def prepare_down(self, tids):
        raise NotImplementedError

    def run_w13(self, qx, sx, out_g, out_u, meta):
        raise NotImplementedError

    def run_down(self, qd, sd, out, meta):
        raise NotImplementedError


class B0OfficialBackend(BaseBackend):
    name = "B0_official_MCTLASS_W8A8"
    output_dtype = "bfloat16"
    note = "torch.ops.vllm.mctlassEx_fused_moe_gemm; fast path disabled via env before torch import"

    def load_weights(self, provider):
        bank = provider.load_w8a8()
        try:
            self.w13_codes = torch.cat([bank["gate"]["codes"], bank["up"]["codes"]], dim=1).contiguous()
            self.w13_scale = torch.cat([bank["gate"]["scale"], bank["up"]["scale"]], dim=1).reshape(E_ALLOC, -1, 1).contiguous()
        except RuntimeError:
            # Sample/small fixtures may have different N_gate/N_up; pad is not used for official backend.
            gs = bank["gate"]["scale"].reshape(E_ALLOC, -1)
            us = bank["up"]["scale"].reshape(E_ALLOC, -1)
            self.w13_codes = torch.cat([bank["gate"]["codes"], bank["up"]["codes"]], dim=1).contiguous()
            self.w13_scale = torch.cat([gs, us], dim=1).reshape(E_ALLOC, -1, 1).contiguous()
        self.down_codes = bank["down"]["codes"].contiguous()
        self.down_scale = bank["down"]["scale"].reshape(E_ALLOC, -1, 1).contiguous()

    def _metadata(self, tids):
        sids, eids, ntp, inv = build_official_metadata(tids, tids.device)
        return {"sids": sids, "eids": eids, "ntp": ntp, "inv": inv}

    def prepare_w13(self, tids):
        return self._metadata(tids)

    def prepare_down(self, tids):
        return self._metadata(tids)

    def _call(self, A, B, C, A_scale, B_scale, meta, topk):
        torch.ops.vllm.mctlassEx_fused_moe_gemm(
            A, B, C, A_scale, B_scale, None, self._tw_ones,
            meta["sids"], meta["eids"], meta["ntp"], int(meta["sids"].numel()),
            int(topk), False, False,
        )

    def _ensure_tw(self, R, device):
        if not hasattr(self, "_tw_ones") or self._tw_ones.numel() != R:
            self._tw_ones = torch.ones((R,), dtype=torch.float32, device=device)

    def run_w13(self, qx, sx, out_g, out_u, meta):
        M = int(qx.shape[0])
        R = int(out_g.shape[0])
        self._ensure_tw(R, qx.device)
        # out_g is [R, N_gate] fp32 buffer; B0 writes bf16 [R, N_gate+N_up].
        # Caller passes separate buffer via out_g only; benchmark handles B0 specially.
        C = self._w13_out
        self._call(qx, self.w13_codes, C, sx.reshape(M, 1).contiguous(),
                   self.w13_scale, meta, self.shapes["topk"])

    def run_down(self, qd, sd, out, meta):
        R = int(qd.shape[0])
        self._ensure_tw(R, qd.device)
        C = self._down_out
        self._call(qd, self.down_codes, C, sd.reshape(R, 1).contiguous(),
                   self.down_scale, meta, 1)


class B1NativeW8A8Backend(BaseBackend):
    name = "B1_native_W8A8_sdot4"
    output_dtype = "float32"
    note = "E7 grouped/w13 sdot4 kernels; requires ./build.sh"

    def load_weights(self, provider):
        self.bank = provider.load_w8a8()

    def prepare_w13(self, tids):
        M = int(tids.shape[0])
        mtile = 1 if M <= 1 else (2 if M <= 8 else 4)
        eids, sids, grid, stats = build_custom_tiles(tids.reshape(-1), E_ALLOC, mtile, tids.device)
        return {"eids": eids, "sids": sids, "grid": grid, "mtile": mtile, "stats": stats}

    def prepare_down(self, tids):
        M = int(tids.shape[0])
        mtile = 1
        eids, sids, grid, stats = build_custom_tiles(tids.reshape(-1), E_ALLOC, mtile, tids.device)
        return {"eids": eids, "sids": sids, "grid": grid, "mtile": mtile, "stats": stats}

    def run_w13(self, qx, sx, out_g, out_u, meta):
        self.libs.w13_sdot4(qx, sx, self.bank["gate"], self.bank["up"],
                            meta["eids"], meta["sids"], meta["grid"], meta["mtile"], 8,
                            out_g, out_u)

    def run_down(self, qd, sd, out, meta):
        self.libs.down_w8_sdot4(qd, sd, self.bank["down"]["codes"], self.bank["down"]["scale"],
                                meta["eids"], meta["sids"], meta["grid"], meta["mtile"], 1, out)


class _MixedBackend(BaseBackend):
    fixed_tag = 0
    fmt_key = "fixed_int4_g32"

    def load_weights(self, provider):
        self.bank = provider.load_packed(self.fmt_key)

    def _meta(self, tids, mtile):
        eids, sids, grid, stats = build_custom_tiles(tids.reshape(-1), E_ALLOC, mtile, tids.device)
        return {"eids": eids, "sids": sids, "grid": grid, "mtile": mtile, "stats": stats}

    def prepare_w13(self, tids):
        M = int(tids.shape[0])
        mtile = 1 if M <= 1 else (2 if M <= 8 else 4)
        return self._meta(tids, mtile)

    def prepare_down(self, tids):
        return self._meta(tids, 1)

    def run_w13(self, qx, sx, out_g, out_u, meta):
        # Current B2/B3 baseline has no W4A8 W13 dual-output kernel; both
        # projections are launched on the same stream inside the timed call.
        self.libs.mixed_sdot4(qx, sx, self.bank["gate"], meta["eids"], meta["sids"],
                              meta["grid"], meta["mtile"], self.fixed_tag, 8, out_g)
        self.libs.mixed_sdot4(qx, sx, self.bank["up"], meta["eids"], meta["sids"],
                              meta["grid"], meta["mtile"], self.fixed_tag, 8, out_u)

    def run_down(self, qd, sd, out, meta):
        self.libs.mixed_sdot4(qd, sd, self.bank["down"], meta["eids"], meta["sids"],
                              meta["grid"], meta["mtile"], self.fixed_tag, 1, out)


class B2FixedInt4G32Backend(_MixedBackend):
    name = "B2_native_Fixed_INT4_G32"
    output_dtype = "float32"
    fixed_tag = 0
    fmt_key = "fixed_int4_g32"
    note = "E7 grouped_mixed_sdot4_reuse fixed_tag=0; W13 = two sequential projection launches"


class B3MixedG32Backend(_MixedBackend):
    name = "B3_native_Mixed_G32"
    output_dtype = "float32"
    fixed_tag = -1
    fmt_key = "mixed_g32"
    note = "E7 grouped_mixed_sdot4_reuse fixed_tag=-1; W13 = two sequential projection launches; G32 only"


BACKEND_CLASSES = {
    "b0": B0OfficialBackend,
    "b1": B1NativeW8A8Backend,
    "b2": B2FixedInt4G32Backend,
    "b3": B3MixedG32Backend,
}


# ---------------------------------------------------------------------------
# Data providers
# ---------------------------------------------------------------------------
class Provider:
    def __init__(self, mode: str, cfg: dict, seed: int, device, shapes: Dict[str, int]):
        self.mode = mode
        self.cfg = cfg
        self.seed = int(seed)
        self.device = device
        self.shapes = shapes
        self._w8 = None
        self._packed: Dict[str, dict] = {}

    def load_w8a8(self):
        if self._w8 is None:
            self._w8 = self._make_w8a8()
        return self._w8

    def load_packed(self, fmt: str):
        if fmt not in self._packed:
            self._packed[fmt] = self._make_packed(fmt)
        return self._packed[fmt]

    def activations(self, M: int):
        raise NotImplementedError

    def _make_w8a8(self):
        raise NotImplementedError

    def _make_packed(self, fmt: str):
        raise NotImplementedError


class SyntheticProvider(Provider):
    """On-the-fly random valid packed weights for performance smoke."""

    def _gen(self):
        g = torch.Generator(device=self.device)
        g.manual_seed(self.seed)
        return g

    def _make_w8a8(self):
        E = int(self.cfg.get("experts", E_ALLOC))
        s = self.shapes
        bank = {}
        g = self._gen()
        for name, N, K in (("gate", s["N_gate"], s["K_w13"]),
                           ("up", s["N_up"], s["K_w13"]),
                           ("down", s["N_down"], s["K_down"])):
            codes = torch.randint(-127, 128, (E, N, K), dtype=torch.int8,
                                  device=self.device, generator=g).contiguous()
            scale = (torch.rand((E, N), dtype=torch.float32, device=self.device, generator=g) * 0.02 + 1e-3).contiguous()
            bank[name] = {"codes": codes, "scale": scale}
        return bank

    def _make_packed(self, fmt: str):
        E = int(self.cfg.get("experts", E_ALLOC))
        G = 32
        s = self.shapes
        g = self._gen()
        bank = {}
        for name, N, K in (("gate", s["N_gate"], s["K_w13"]),
                           ("up", s["N_up"], s["K_w13"]),
                           ("down", s["N_down"], s["K_down"])):
            if K % G != 0:
                raise ValueError(f"K={K} not divisible by G={G}")
            data = torch.randint(0, 256, (E, N, K // 2), dtype=torch.uint8,
                                 device=self.device, generator=g).contiguous()
            sc = torch.randint(1, 127, (E, N, K // G), dtype=torch.uint8,
                               device=self.device, generator=g)
            if fmt == "mixed_g32":
                tagbits = torch.randint(0, 2, (E, N, K // G), dtype=torch.uint8,
                                        device=self.device, generator=g) << 7
                sc = (sc | tagbits).contiguous()
            else:
                sc = sc.contiguous()
            amax = (torch.rand((E,), dtype=torch.float32, device=self.device, generator=g) * 0.05 + 1e-3).contiguous()
            bank[name] = {"data": data, "scales": sc, "amax": amax}
        return bank

    def activations(self, M: int):
        s = self.shapes
        topk = int(s["topk"])
        g = self._gen()
        g.manual_seed(self.seed + 100000 + M)
        X = torch.randn((M, s["K_w13"]), dtype=torch.float32, device=self.device, generator=g).contiguous()
        # random distinct top-k experts per token
        scores = torch.rand((M, E_ALLOC), dtype=torch.float32, device=self.device, generator=g)
        tids = torch.topk(scores, k=topk, dim=1).indices.to(torch.int32).contiguous()
        tw = torch.softmax(torch.randn((M, topk), dtype=torch.float32, device=self.device, generator=g), dim=1).to(torch.float32).contiguous()
        R = M * topk
        qd, sd = quant_activation_torch(
            torch.randn((R, s["K_down"]), dtype=torch.float32, device=self.device, generator=g).contiguous()
        )
        return {"X": X, "tids": tids, "tw": tw, "qd": qd, "sd": sd}


class SampleProvider(Provider):
    """Small deterministic JSON fixture generated by data/generate_synthetic.py.

    The fixture is padded to E_ALLOC=256 expert slots with zero weights so that
    kernels with the standard E_ALLOC=256 guard can be invoked.
    """

    def __init__(self, mode, cfg, seed, device, shapes, data_root=None):
        super().__init__(mode, cfg, seed, device, shapes)
        from reference import quantize_fixed_int4_g32, quantize_mixed_g32, quantize_weight_int8_per_channel
        path = Path(cfg.get("output_file", "data/generated/sample_data.json"))
        if not path.is_absolute():
            path = ROOT / path
        if not path.is_file():
            raise FileNotFoundError(
                f"sample fixture missing: {path}; run python3 data/generate_synthetic.py first"
            )
        raw = json.loads(path.read_text())
        self.raw = raw
        self._qref = (quantize_fixed_int4_g32, quantize_mixed_g32, quantize_weight_int8_per_channel)

    def _pad_rows(self, rows, fill):
        out = list(rows)
        while len(out) < E_ALLOC:
            out.append(fill() if callable(fill) else fill)
        return out

    def _make_w8a8(self):
        qfn = self._qref[2]
        Eraw = int(self.raw["meta"]["experts"])
        bank = {}
        for name in ("gate", "up", "down"):
            codes, scales = [], []
            for e in range(Eraw):
                q, s = qfn(self.raw["W"][name][e])
                codes.append(torch.tensor(q, dtype=torch.int8))
                scales.append(torch.tensor(s, dtype=torch.float32))
            N = len(codes[0])
            K = len(codes[0][0])
            codes = codes + [torch.zeros((N, K), dtype=torch.int8)] * (E_ALLOC - Eraw)
            scales = scales + [torch.zeros((N,), dtype=torch.float32)] * (E_ALLOC - Eraw)
            bank[name] = {
                "codes": torch.stack(codes).to(self.device).contiguous(),
                "scale": torch.stack(scales).to(self.device).contiguous(),
            }
        return bank

    def _make_packed(self, fmt: str):
        qfn = self._qref[0] if fmt == "fixed_int4_g32" else self._qref[1]
        G = int(self.raw["meta"]["G"])
        Eraw = int(self.raw["meta"]["experts"])
        bank = {}
        for name in ("gate", "up", "down"):
            datas, scales, amaxs = [], [], []
            for e in range(Eraw):
                p = qfn(self.raw["W"][name][e], G)
                datas.append(torch.tensor([list(r) for r in p["data"]], dtype=torch.uint8))
                scales.append(torch.tensor([list(r) for r in p["scales"]], dtype=torch.uint8))
                amaxs.append(float(p["amax"]))
            N, halfK = datas[0].shape
            ng = scales[0].shape[1]
            zero_d = torch.zeros((N, halfK), dtype=torch.uint8)
            zero_s = torch.zeros((N, ng), dtype=torch.uint8)
            pad_d = [zero_d] * (E_ALLOC - Eraw)
            pad_s = [zero_s] * (E_ALLOC - Eraw)
            bank[name] = {
                "data": torch.stack(datas + pad_d).to(self.device).contiguous(),
                "scales": torch.stack(scales + pad_s).to(self.device).contiguous(),
                "amax": torch.tensor(amaxs + [0.0] * (E_ALLOC - Eraw), dtype=torch.float32, device=self.device).contiguous(),
            }
        return bank

    def activations(self, M: int):
        meta = self.raw["meta"]
        if M > int(meta["M"]):
            raise ValueError(f"sample fixture only has M={meta['M']} tokens; request M<=that")
        X = torch.tensor(self.raw["X"][:M], dtype=torch.float32, device=self.device).contiguous()
        tids = torch.tensor(self.raw["topk_ids"][:M], dtype=torch.int32, device=self.device).contiguous()
        tw = torch.tensor(self.raw["topk_weights"][:M], dtype=torch.float32, device=self.device).contiguous()
        R = M * int(meta["topk"])
        g = torch.Generator(device=self.device)
        g.manual_seed(self.seed + 500000 + M)
        qd, sd = quant_activation_torch(
            torch.randn((R, self.shapes["K_down"]), dtype=torch.float32,
                        device=self.device, generator=g).contiguous()
        )
        return {"X": X, "tids": tids, "tw": tw, "qd": qd, "sd": sd}


class RealProvider(Provider):
    """Load external real Layer0 packed weights and captured activations.

    No real weights/activations are bundled. Configure KIT_DATA_ROOT and the
    paths in data/configs/real.example.json.
    """

    def __init__(self, mode, cfg, seed, device, shapes, data_root=None):
        super().__init__(mode, cfg, seed, device, shapes)
        root = Path(data_root or os.environ.get("KIT_DATA_ROOT", "/data/experiments"))
        self.data_root = root
        self.weights_dir = self._resolve(cfg["layer0_weights_dir"])
        self.activation_dir = self._resolve(cfg["activation_store_dir"])
        self.activation_src = self._resolve(cfg.get("activation_store_src", "issue89_activation_replay/src"))
        self.layer = int(cfg.get("layer", 0))
        self.split = cfg.get("activation_split", "heldout")
        self.stage = cfg.get("activation_stage", "prefill")
        self._store = None
        self.wf = cfg.get("weight_files", {})
        self.expected_sha = cfg.get("expected_w8_sha256", {})

    def _resolve(self, p: str) -> Path:
        q = Path(p)
        return q if q.is_absolute() else (self.data_root / q)

    def _check_w8_hashes(self):
        import hashlib

        for fname, expect in self.expected_sha.items():
            fp = self.weights_dir / fname
            if not fp.is_file():
                raise FileNotFoundError(f"missing real weights file: {fp}")
            h = hashlib.sha256()
            with open(fp, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            got = h.hexdigest()
            if got != expect:
                raise RuntimeError(f"sha256 mismatch for {fp}: got {got}, expected {expect}")

    def _make_w8a8(self):
        self._check_w8_hashes()
        bank = {}
        for name in ("gate", "up", "down"):
            fp = self.weights_dir / self.wf[f"{name}_w8a8"]
            d = torch.load(fp, map_location="cpu", weights_only=False)
            if d["codes"].shape[0] != E_ALLOC:
                raise ValueError(f"{fp}: expected E={E_ALLOC}, got {tuple(d['codes'].shape)}")
            bank[name] = {
                "codes": d["codes"].to(self.device).contiguous(),
                "scale": d["scale"].to(self.device).contiguous(),
            }
        return bank

    def _make_packed(self, fmt: str):
        bank = {}
        for name in ("gate", "up", "down"):
            fp = self.weights_dir / self.wf[f"{name}_{fmt}"]
            d = torch.load(fp, map_location="cpu", weights_only=False)
            if int(d.get("G", 32)) != 32:
                raise ValueError(f"{fp}: only G=32 kernels are supported")
            if d["data"].shape[0] != E_ALLOC:
                raise ValueError(f"{fp}: expected E={E_ALLOC}, got {tuple(d['data'].shape)}")
            bank[name] = {
                "data": d["data"].to(self.device).contiguous(),
                "scales": d["scales"].to(self.device).contiguous(),
                "amax": d["amax"].reshape(-1).to(self.device).float().contiguous(),
            }
        return bank

    def _load_store(self):
        if self._store is not None:
            return self._store
        if str(self.activation_src) not in sys.path:
            sys.path.insert(0, str(self.activation_src))
        from activation_store import load_activation_store

        self._store = load_activation_store(str(self.activation_dir), layers=[self.layer])
        return self._store

    def activations(self, M: int):
        store = self._load_store()
        bucket = store["data"].get((self.layer, self.split, self.stage))
        if bucket is None:
            raise RuntimeError(f"activation bucket missing: {(self.layer, self.split, self.stage)}")
        x_all = bucket["x"]
        if x_all.shape[0] < M:
            raise RuntimeError(f"only {x_all.shape[0]} real tokens available; M={M}")
        sidx = bucket.get("sample_idx")
        if sidx is not None and sidx.numel() == x_all.shape[0]:
            best_si, best_inds = None, None
            for si in sidx.unique().tolist():
                inds = (sidx == si).nonzero(as_tuple=False).squeeze(-1)
                if best_inds is None or inds.numel() > best_inds.numel():
                    best_si, best_inds = si, inds
            if best_inds is not None and best_inds.numel() >= M:
                inds = best_inds[:M]
                X = x_all[inds]
                tids = bucket["topk_ids"][inds]
                tw = bucket["topk_weights"][inds]
            else:
                idx = torch.linspace(0, x_all.shape[0] - 1, M).round().long()
                X = x_all[idx]
                tids = bucket["topk_ids"][idx]
                tw = bucket["topk_weights"][idx]
        else:
            X = x_all[:M]
            tids = bucket["topk_ids"][:M]
            tw = bucket["topk_weights"][:M]
        X = X.to(torch.float32).to(self.device).contiguous()
        tids = tids.to(torch.int32).to(self.device).contiguous()
        tw = tw.to(torch.float32).to(self.device).contiguous()
        if int(tids.min()) < 0 or int(tids.max()) >= E_ALLOC:
            raise ValueError("illegal expert ids in real activations")
        return {"X": X, "tids": tids, "tw": tw}


def load_shapes(mode: str, cfg: dict) -> Dict[str, int]:
    if mode == "sample" and "N_gate" in cfg:
        return {
            "K_w13": int(cfg["K_w13"]),
            "N_gate": int(cfg["N_gate"]),
            "N_up": int(cfg["N_up"]),
            "K_down": int(cfg["K_down"]),
            "N_down": int(cfg["N_down"]),
            "topk": int(cfg.get("topk", 2)),
        }
    return dict(TARGET_SHAPES)


def time_callable(fn, warmup: int, rounds: int, reps: int):
    import statistics

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    vals = []
    for _ in range(rounds):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        for _ in range(reps):
            fn()
        e.record()
        torch.cuda.synchronize()
        vals.append(float(s.elapsed_time(e)) / reps)
    sv = sorted(vals)
    mean = statistics.mean(vals)
    std = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return {
        "median_ms": statistics.median(vals),
        "mean_ms": mean,
        "std_ms": std,
        "cv_percent": 100.0 * std / mean if mean else 0.0,
        "p95_ms": sv[min(len(sv) - 1, int(math.ceil(0.95 * len(sv)) - 1))],
        "raw_rounds_ms": vals,
    }
