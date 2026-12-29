#!/usr/bin/env python3
"""Static environment check for the Issue #89 W4A8 GEMM kit.

Default mode performs NO GPU calls and does not import torch/vllm/mctlassEx.
It checks filesystem paths, environment variables, SDK compiler availability,
package metadata, and the presence of required kit files.

Use `--runtime-import` only when you explicitly want to import torch/vllm and
report their versions (still no GPU tensor/kernel is executed).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]

EXPECTED = {
    "python": "3.12.x (3.10+ supported for CPU reference)",
    "maca_sdk": "3.10.3.5",
    "mxcc": "1.0.0 (a4e493749b)",
    "torch": "2.13.0+metax3.10.3.3",
    "vllm": "0.33.0+empty.kernvane.g1c9191ce1e21",
    "vllm_metax": "0.33.0+kernvane.g1c9191ce1e21.precompiled",
    "mctlassex": "0.1.1+metax3.10.3.3torch2.13",
}

REQUIRED_FILES = [
    "README.md",
    "PROJECT_CONTEXT.md",
    "HANDOFF.md",
    "docs/background.md",
    "docs/quantization_spec.md",
    "docs/kernel_interface.md",
    "docs/baseline_results.md",
    "docs/optimization_history.md",
    "docs/known_issues.md",
    "docs/development_guide.md",
    "reference/__init__.py",
    "reference/formats.py",
    "reference/quantization.py",
    "reference/gemm.py",
    "data/manifest.json",
    "build.sh",
    "run_tests.sh",
    "run_benchmark.sh",
]

REQUIRED_KERNEL_FILES = [
    "kernels/common/grouped_moe.cu",
    "kernels/common/w13.cu",
    "kernels/common/grouping.cu",
    "kernels/common/moe_ops.cu",
    "kernels/common/mixed_encoding.cuh",
    "kernels/common/legacy/common/mixed_encoding.cuh",
]


def _version_of_module(name: str):
    spec = importlib.util.find_spec(name)
    if spec is None:
        return None
    try:
        from importlib import metadata

        return metadata.version(name)
    except Exception:
        return "present (version metadata unavailable)"


def check(sdk_root: Path, require_sdk: bool, runtime_import: bool) -> Dict[str, object]:
    report: Dict[str, object] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "expected": EXPECTED,
        "checks": {},
        "warnings": [],
        "errors": [],
        "gpu_hidden": os.environ.get("CUDA_VISIBLE_DEVICES", "") == "",
    }
    checks: Dict[str, object] = {}

    missing_files = [f for f in REQUIRED_FILES if not (ROOT / f).is_file()]
    missing_kernels = [f for f in REQUIRED_KERNEL_FILES if not (ROOT / f).is_file()]
    checks["kit_files"] = {"ok": not missing_files and not missing_kernels,
                           "missing": missing_files + missing_kernels}
    if missing_files or missing_kernels:
        report["errors"].append("missing required kit files: " + ", ".join(missing_files + missing_kernels))

    sdk = Path(os.environ.get("MACA_PATH", str(sdk_root)))
    mxcc_candidates = [sdk / "mxgpu_llvm" / "bin" / "mxcc", sdk / "bin" / "mxcc"]
    mxcc = next((p for p in mxcc_candidates if p.is_file() and os.access(p, os.X_OK)), None)
    if mxcc is None:
        mxcc = shutil.which("mxcc")
    sdk_info: Dict[str, object] = {
        "sdk_root": str(sdk),
        "exists": sdk.is_dir(),
        "mxcc": str(mxcc) if mxcc else None,
        "include_dir": str(sdk / "include"),
        "include_exists": (sdk / "include").is_dir(),
        "version_output": None,
    }
    if mxcc:
        try:
            proc = subprocess.run([str(mxcc), "--version"], capture_output=True, text=True, timeout=15)
            sdk_info["version_output"] = (proc.stdout + proc.stderr).strip()
        except Exception as exc:  # pragma: no cover - defensive
            sdk_info["version_output"] = f"error: {exc}"
    checks["maca_sdk"] = sdk_info
    if mxcc is None or not sdk.is_dir():
        (report["errors"] if require_sdk else report["warnings"]).append(
            "MACA SDK/mxcc not found; set MACA_PATH (target: MACA 3.10.3.5)"
        )

    checks["compiler_in_path"] = shutil.which("mxcc") is not None
    checks["env_vars"] = {
        k: os.environ.get(k, "")
        for k in ("MACA_PATH", "MACA_HOME", "CUDA_HOME", "CUDA_VISIBLE_DEVICES", "KIT_DATA_ROOT")
    }

    modules = {m: _version_of_module(m) for m in ("torch", "vllm", "vllm_metax", "mctlassEx", "numpy")}
    checks["modules_metadata"] = modules
    if modules.get("torch") is None:
        report["warnings"].append("torch not found in current Python environment (CPU reference/tests still work)")
    if modules.get("vllm_metax") is None or modules.get("mctlassEx") is None:
        report["warnings"].append("B0 official MCTLASS backend will be unavailable without vllm_metax/mctlassEx")

    if runtime_import:
        imported: Dict[str, object] = {}
        for m in ("torch", "vllm", "vllm_metax", "mctlassEx"):
            if importlib.util.find_spec(m) is None:
                imported[m] = "not installed"
                continue
            try:
                mod = __import__(m)
                imported[m] = getattr(mod, "__version__", "imported")
            except Exception as exc:
                imported[m] = f"import error: {exc}"
                report["warnings"].append(f"runtime import failed for {m}: {exc}")
        checks["runtime_import"] = imported

    # CPU reference import check (standard library only)
    try:
        sys.path.insert(0, str(ROOT))
        import reference  # noqa: F401
        checks["cpu_reference_import"] = True
    except Exception as exc:
        checks["cpu_reference_import"] = False
        report["errors"].append(f"CPU reference import failed: {exc}")

    report["checks"] = checks
    report["ok"] = not report["errors"]
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sdk-root", default=os.environ.get("MACA_PATH", "/data/opt/maca-3.10.3"))
    ap.add_argument("--require-sdk", action="store_true", help="treat missing SDK as error")
    ap.add_argument("--runtime-import", action="store_true",
                    help="import torch/vllm to print versions (does not run GPU work)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    report = check(Path(args.sdk_root), args.require_sdk, args.runtime_import)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"python: {report['python_version']}  platform: {report['platform']}")
        c = report["checks"]
        print(f"kit files ok: {c['kit_files']['ok']}")
        print(f"MACA SDK root: {c['maca_sdk']['sdk_root']} exists={c['maca_sdk']['exists']}")
        print(f"mxcc: {c['maca_sdk']['mxcc']}")
        if c["maca_sdk"]["version_output"]:
            print(c["maca_sdk"]["version_output"])
        print(f"modules (metadata): {c['modules_metadata']}")
        print(f"CPU reference import: {c['cpu_reference_import']}")
        for w in report["warnings"]:
            print(f"WARNING: {w}")
        for e in report["errors"]:
            print(f"ERROR: {e}")
        print("RESULT:", "OK" if report["ok"] else "FAIL")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
