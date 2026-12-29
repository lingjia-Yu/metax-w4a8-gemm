# GITHUB_PREPARATION — Repository Readiness Review

Target repository name: `metax-w4a8-gemm` (private GitHub repository planned).
This stage only creates a local Git repository on branch `main`. **No remote is
configured and no `git push` has been performed.** Wait for maintainer review
and authorization before uploading.

## 1. Repository size / completeness

- Handoff tree before `.git`: **94 files, approximately 1.2 MB** uncompressed,
  measured 2026-12-29 (no build artifacts, no generated sample fixture, no
  `__pycache__`).
- Historical evidence is text/CSV/JSON/Markdown (~350 KB); no model weights,
  activation tensors, SDK binaries, or compiled `.so` files are included.
- Engineering completeness:
  - [x] README suitable for GitHub project landing page
  - [x] CONTRIBUTING.md
  - [x] CHANGELOG.md
  - [x] `.gitignore`
  - [x] Technical docs (background, quantization spec, kernel interface,
        baseline results, optimization history, known issues, development guide)
  - [x] Extracted original kernel sources + provenance/hashes
  - [x] Pure-Python CPU reference + unit tests (16/16 PASS)
  - [x] Environment setup/check scripts (no hardcoded secret; SDK path env-driven)
  - [x] Unified build/test/benchmark entry points
  - [x] Three data modes (synthetic/sample/real) with configs, generator, manifest
  - [x] Local git repo initialized on branch `main`
  - [ ] Remote GitHub repository creation / push (intentionally deferred)
  - [ ] Project license selection (intentionally deferred; not chosen here)

## 2. Suggested files to commit

All files currently in the tree are intended for the initial local commit:

- Root: `README.md`, `PROJECT_CONTEXT.md`, `HANDOFF.md`,
  `GITHUB_PREPARATION.md`, `CONTRIBUTING.md`, `CHANGELOG.md`,
  `THIRD_PARTY_NOTICES.md`, `.gitignore`, `build.sh`, `run_tests.sh`,
  `run_benchmark.sh`
- `docs/*.md` (7 files)
- `environment/{setup_env.sh,check_env.py,requirements.txt}`
- `kernels/common/*` + `kernels/{w8a8,int4_g32,mixed_g32,historical}/`
- `reference/*`
- `data/{README.md,manifest.json,generate_synthetic.py,configs/*.json}`
- `benchmarks/{README.md,backend.py,benchmark.py}`
- `tests/{README.md,test_*.py}`
- `scripts/static_check.py`
- `results/README.md` and `results/historical/*` (frozen evidence + provenance)

## 3. Suggested files to ignore (enforced by `.gitignore`)

- `build/`, `*.so`, object/temp files
- `data/generated/` (generated tiny sample fixture)
- `results/benchmark_*.csv`, `results/gpu_correctness_*.csv`, `logs/`, `*.log`
- `__pycache__/`, `*.pyc`, virtualenvs, pytest cache
- weights/models/datasets/activations (`*.pt`, `*.pth`, `*.safetensors`, `*.bin`,
  `*.npz`, `*.npy`, `models/`, `weights/`, `activations/`)
- secrets/machine config (`*_askpass*`, `kvssh.sh`, `kv_new_ssh.sh`, `.env`,
  private keys)
- OS/editor junk

## 4. Files requiring manual authorization / review before upload

Even for a private repository, review the following with the project owner:

1. **Internal kernel sources** (`kernels/common/*`, `kernels/historical/*`) —
   originated from internal Issue #89 experiments; confirm authorization to
   copy into GitHub. Record source/hash already present in provenance.
2. **Historical reports/CSVs/JSON** (`results/historical/*`) — internal
   experiment results and audit documents; may contain internal server paths
   (e.g. `/data/experiments/...`), hostnames, weight file SHA-256 hashes, and
   environment details. Confirm they may be stored in the team GitHub.
3. **Notebook/environment metadata** (`results/historical/e9a_environment.json`)
   — includes host/path/GPU info but no credentials/passwords/API keys. Review
   before public release.
4. **Contribution/ownership notices** (`THIRD_PARTY_NOTICES.md`) — confirm no
   external third-party code obligation; no license file added yet.
5. If repository visibility changes from **private** to public: re-audit
   historical paths/results and internal source authorization first.

## 5. Git security and compliance check results

Checked during handoff packaging (CPU static checks only):

- [x] No full model weights or expert weight files
- [x] No real activation tensors or datasets
- [x] No API keys, SSH private keys, passwords, tokens, askpass scripts
- [x] No MACA SDK headers/libraries or third-party binary libraries
- [x] No compiled `.so` files or generated build artifacts
- [x] Reused source provenance/license status recorded in
  `THIRD_PARTY_NOTICES.md` + `results/historical/provenance.json`
- [x] Project-wide open-source license intentionally not specified
- [x] Machine-specific configs/logs excluded; runtime paths via env/config
- [x] No changes made to formal Kernvane repo or its git state
- [x] Local git repo initialized on `main` with stdlib-only root commit; no
      remote added, no push executed

`scripts/static_check.py` validates required files, Python syntax, shell syntax,
forbidden binary suffixes, and secret patterns; `git status` should be clean
after the initial commit and ignored artifacts should not be tracked.

## 6. Not yet verified functionality (do not represent as done)

- `build.sh` actual MACA 3.10.3.5 compilation of extracted kernels
- GPU execution of B1/B2/B3 native kernels from this kit
- GPU correctness of B0 official path with fast path disabled
- `benchmarks/backend.py`, `benchmarks/benchmark.py` on GPU (synthetic, sample,
  real modes)
- `tests/test_gpu_correctness.py` on GPU
- Real data mode against external Layer0 weights/activations
- Any W4A8 speedup claim; B2/B3 single-op baseline remains to be measured
- G16 kernel (not implemented)

## 7. Next steps after maintainer approval

1. Review this file and authorization items; decide repository visibility and
   license.
2. Run GPU H1 clean-baseline workflow described in `HANDOFF.md` /
   `docs/development_guide.md`; keep raw results and update docs.
3. Create private GitHub repo `metax-w4a8-gemm`, add remote, and push only after
   explicit instruction. (Not performed in this session.)
