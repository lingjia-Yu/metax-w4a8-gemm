#!/usr/bin/env python3
"""Generate a deterministic small-sample fixture for CPU/functional tests.

The generated JSON is intentionally small and is NOT a model weight artifact.
No full model weights, SDK binaries, or real activation data are produced.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reference import (  # noqa: E402
    quantize_fixed_int4_g32,
    quantize_mixed_g32,
    quantize_weight_int8_per_channel,
)


def _randn_like(rng: random.Random, shape, scale=1.0):
    if len(shape) == 2:
        return [[round(rng.gauss(0.0, scale), 6) for _ in range(shape[1])] for _ in range(shape[0])]
    if len(shape) == 3:
        return [_randn_like(rng, shape[1:], scale) for _ in range(shape[0])]
    raise ValueError(shape)


def _pack_bytes_rows(rows):
    return [row.hex() if isinstance(row, (bytes, bytearray)) else "".join(f"{b:02x}" for b in row) for row in rows]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(ROOT / "data/configs/sample.json"))
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out_path = Path(args.output or (ROOT / cfg["output_file"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(cfg["seed"]))
    E = int(cfg["experts"])
    M = int(cfg["M"])
    K13 = int(cfg["K_w13"])
    Kd = int(cfg["K_down"])
    Ng = int(cfg["N_gate"])
    Nu = int(cfg["N_up"])
    Nd = int(cfg["N_down"])
    G = int(cfg["G"])
    topk = int(cfg["topk"])

    W = {
        "gate": _randn_like(rng, (E, Ng, K13), 0.25),
        "up": _randn_like(rng, (E, Nu, K13), 0.25),
        "down": _randn_like(rng, (E, Nd, Kd), 0.25),
    }
    X = [[round(rng.gauss(0.0, 1.0), 6) for _ in range(K13)] for _ in range(M)]
    topk_ids = []
    topk_weights = []
    for m in range(M):
        experts = list(range(E))
        rng.shuffle(experts)
        chosen = experts[:topk]
        raw_w = [math.exp(0.3 * rng.random()) for _ in range(topk)]
        s = sum(raw_w)
        topk_ids.append(chosen)
        topk_weights.append([round(w / s, 6) for w in raw_w])

    # Also write an expected full-precision sample for CPU reference tests.
    data = {
        "meta": {
            "seed": int(cfg["seed"]),
            "experts": E,
            "M": M,
            "K_w13": K13,
            "K_down": Kd,
            "N_gate": Ng,
            "N_up": Nu,
            "N_down": Nd,
            "G": G,
            "topk": topk,
            "note": "small deterministic fixture; not a performance target",
        },
        "X": X,
        "topk_ids": topk_ids,
        "topk_weights": topk_weights,
        "W": W,
    }
    out_path.write_text(json.dumps(data, indent=2))
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
