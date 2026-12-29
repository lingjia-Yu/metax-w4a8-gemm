"""Numerical error metrics shared by CPU tests and GPU correctness scripts."""

from __future__ import annotations

import math
from typing import Sequence


def rel_l2_percent(ref: Sequence[Sequence[float]], got: Sequence[Sequence[float]]) -> float:
    se = 0.0
    sr = 0.0
    for rrow, grow in zip(ref, got):
        if len(rrow) != len(grow):
            raise ValueError("shape mismatch")
        for rv, gv in zip(rrow, grow):
            rv = float(rv)
            gv = float(gv)
            se += (gv - rv) ** 2
            sr += rv ** 2
    if sr == 0.0:
        return 0.0 if se == 0.0 else float("inf")
    return 100.0 * math.sqrt(se / sr)


def max_abs_diff(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    out = 0.0
    for ra, rb in zip(a, b):
        for va, vb in zip(ra, rb):
            d = abs(float(va) - float(vb))
            if d > out:
                out = d
    return out


def cosine_similarity(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for ra, rb in zip(a, b):
        for va, vb in zip(ra, rb):
            va = float(va)
            vb = float(vb)
            dot += va * vb
            na += va * va
            nb += vb * vb
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return dot / math.sqrt(na * nb)


def quant_snr_db(ref: Sequence[Sequence[float]], got: Sequence[Sequence[float]]) -> float:
    se = 0.0
    sr = 0.0
    for rrow, grow in zip(ref, got):
        for rv, gv in zip(rrow, grow):
            rv = float(rv)
            gv = float(gv)
            se += (gv - rv) ** 2
            sr += rv ** 2
    if se == 0.0:
        return float("inf")
    if sr == 0.0:
        return float("-inf")
    return 10.0 * math.log10(sr / se)
