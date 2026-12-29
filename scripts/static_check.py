#!/usr/bin/env python3
"""Lightweight static checks for the handoff repository (no GPU, no network).

Checks file completeness, Python syntax, shell syntax, forbidden binary/secret
patterns, and reference import/tests can be run separately by run_tests.sh.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED = [
    "README.md", "PROJECT_CONTEXT.md", "HANDOFF.md", "GITHUB_PREPARATION.md",
    "CONTRIBUTING.md", "CHANGELOG.md", "THIRD_PARTY_NOTICES.md", ".gitignore",
    "docs/background.md", "docs/quantization_spec.md", "docs/kernel_interface.md",
    "docs/baseline_results.md", "docs/optimization_history.md",
    "docs/known_issues.md", "docs/development_guide.md",
    "environment/setup_env.sh", "environment/check_env.py",
    "environment/requirements.txt",
    "kernels/common/grouped_moe.cu", "kernels/common/w13.cu",
    "kernels/common/grouping.cu", "kernels/common/moe_ops.cu",
    "kernels/common/mixed_encoding.cuh",
    "kernels/common/legacy/common/mixed_encoding.cuh",
    "reference/__init__.py", "reference/formats.py",
    "reference/quantization.py", "reference/gemm.py", "reference/metrics.py",
    "data/manifest.json", "data/generate_synthetic.py",
    "data/configs/synthetic.json", "data/configs/sample.json",
    "data/configs/real.example.json",
    "benchmarks/backend.py", "benchmarks/benchmark.py",
    "tests/test_quantization.py", "tests/test_gemm_reference.py",
    "tests/test_cpu_reference.py", "tests/test_gpu_correctness.py",
    "build.sh", "run_tests.sh", "run_benchmark.sh",
    "results/historical/L2_inventory.md",
    "results/historical/L2_baseline_audit.md",
    "results/historical/L2_existing_benchmarks.csv",
    "results/historical/L2_optimization_history.md",
    "results/historical/L2_bottleneck_analysis.md",
    "results/historical/L2_experiment_plan.md",
]

SHELL_SCRIPTS = [
    "build.sh", "run_tests.sh", "run_benchmark.sh", "environment/setup_env.sh",
]

FORBIDDEN_PATTERNS = [
    (re.compile(r"36\." + r"150\." + r"116\." + r"130"), "server public IP"),
    (re.compile(r"Mx[78][@Q][A-Za-z0-9@#]{6,}"), "server password-like token"),
    (re.compile(r"BEGIN (RSA |OPENSSH |EC )?PRIVATE KEY"), "private key"),
]

FORBIDDEN_SUFFIXES = {".pt", ".pth", ".safetensors", ".bin", ".so", ".o", ".a", ".npz", ".npy"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    errors = []
    warnings = []
    for f in REQUIRED:
        if not (ROOT / f).is_file():
            errors.append(f"missing required file: {f}")

    py_files = sorted(p for p in ROOT.rglob("*.py") if ".git" not in p.parts)
    py_errors = []
    for p in py_files:
        proc = subprocess.run([sys.executable, "-m", "py_compile", str(p)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            py_errors.append(f"{p.relative_to(ROOT)}: {proc.stderr.strip()}")
    errors.extend(py_errors)

    sh_errors = []
    for rel in SHELL_SCRIPTS:
        p = ROOT / rel
        if p.is_file():
            proc = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
            if proc.returncode != 0:
                sh_errors.append(f"{rel}: {proc.stderr.strip()}")
    errors.extend(sh_errors)

    forbidden_hits = []
    forbidden_bins = []
    total_text_bytes = 0
    for p in sorted(ROOT.rglob("*")):
        if ".git" in p.parts:
            continue
        if p.is_file() and p.suffix.lower() in FORBIDDEN_SUFFIXES:
            forbidden_bins.append(str(p.relative_to(ROOT)))
        if p.is_file() and p.suffix.lower() in {".md", ".csv", ".json", ".py", ".sh", ".cu", ".cuh", ".txt", ".yml", ".yaml"}:
            try:
                txt = p.read_text(errors="ignore")
            except Exception:
                continue
            total_text_bytes += len(txt)
            for rx, label in FORBIDDEN_PATTERNS:
                if rx.search(txt):
                    forbidden_hits.append(f"{p.relative_to(ROOT)}: {label}")
    errors.extend(f"forbidden binary file: {x}" for x in forbidden_bins)
    errors.extend(f"forbidden secret pattern: {x}" for x in forbidden_hits)

    # Verify historical evidence file sizes match source copies (sanity >0).
    zero_files = [str(p.relative_to(ROOT)) for p in (ROOT / "results/historical").glob("*") if p.is_file() and p.stat().st_size == 0]
    if zero_files:
        warnings.append("empty historical files: " + ", ".join(zero_files))

    report = {
        "ok": not errors,
        "root": str(ROOT),
        "python_files_checked": len(py_files),
        "shell_scripts_checked": len(SHELL_SCRIPTS),
        "required_files": len(REQUIRED),
        "errors": errors,
        "warnings": warnings,
        "forbidden_hits": forbidden_hits,
        "forbidden_binaries": forbidden_bins,
        "text_bytes": total_text_bytes,
    }
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"required={report['required_files']} python={report['python_files_checked']} shell={report['shell_scripts_checked']}")
        for w in warnings:
            print("WARNING:", w)
        for e in errors:
            print("ERROR:", e)
        print("STATIC CHECK:", "PASS" if report["ok"] else "FAIL")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
