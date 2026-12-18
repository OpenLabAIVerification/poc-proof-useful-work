# Standalone Pearl PoUW Cost Harness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and run a standalone harness that measures Pearl's NoisyGEMM prover and verifier cost on this H100 NVL, producing raw per-shape records and a results note.

**Architecture:** A pinned Pearl checkout is built with a user-local toolchain into a dedicated `.venv`; a thin Python harness wraps its prover path behind explicit L0–L3 calls and invokes verification in a separate process. Pure-Python records, orchestration, timing, and reporting are tested without a GPU; Pearl integration is tested on the H100. The arena and its environment are never used.

**Tech Stack:** Python 3.12, `uv`, micromamba-installed CUDA 13.0.3 toolkit, Rust via rustup, PyTorch 2.11.0 (cu130), Pearl at a pinned commit, pytest.

**Spec:** `docs/EXPERIMENT.md`

## Global Constraints

- No root, no `sudo`, no Docker or other containers. Every downloaded tool, cache, and toolchain lives under the repository's ignored `.tools/` directory; the Python environment is the repository's ignored `.venv/`.
- Never activate, modify, or install into `exp/varena/.venv` or change anything under `exp/varena`.
- Pin Pearl to commit `42dcf7777af880e4de14fe8334b35a76080aa64c`. Edits needed to make it standalone live as patch files under `harness/patches/`; do not silently edit the checkout.
- Record Pearl commit, CUDA toolkit, Torch, driver, GPU model, clocks/power, Python, and Rust versions with every run.
- All comparisons use the same H100 NVL and the same software build. Peak utilization uses a measured plain int8 GEMM calibration, never a vendor theoretical peak.
- One-time commitments are setup cost, not per-job cost. Steady-state timing uses a fixed key and a guaranteed-miss target. Forced-hit proof work is measured and reported separately.
- Every attempted shape gets a record, including unsupported shapes and errors.
- Never describe any result as serving overhead, available arena slack, or verified inference.

## Review Focus

- `m=1` and other small token counts may be rejected by Pearl's kernels: record the shape as `unsupported` and continue the sweep.
- Very large `lm_head` shapes may exhaust GPU memory during setup or timing: record the failure, free tensors, and continue with the next shape.
- The verifier process may crash, time out, print invalid JSON, or exit non-zero: treat every one of those as rejection, never as acceptance.
- Proof generation may be unavailable or too slow: keep it out of L2, record it as `blocked`, and fall back only to labelled fixture verification.
- An interrupted run may leave a partial final JSONL line: resume must ignore that line without duplicating or losing completed samples.

---

### Task 1: User-local toolchain and dedicated `.venv`

**Files:**
- Modify: `.gitignore`
- Create: `harness/configs/toolchain.env`
- Create: `harness/scripts/env.sh`
- Create: `harness/scripts/bootstrap.sh`
- Create: `harness/scripts/check_env.sh`

**Interfaces:**
- Produces: `.venv/` with Python 3.12, `.tools/cuda/bin/nvcc` 13.0.3, `.tools/rust/cargo/bin/cargo`, and `.pearl/src` at the pinned commit.
- Produces: `harness/scripts/env.sh`, which every later script sources to put `.tools/bin`, CUDA, Cargo, and `.venv/bin` on `PATH` and to set `CUDA_HOME`, `UV_CACHE_DIR`, `CONDA_PKGS_DIRS`, `CARGO_HOME`, and `RUSTUP_HOME` inside the repository.

- [x] **Step 1: Add ignored paths**

Append to `.gitignore`:

```gitignore
.venv/
.tools/
.pearl/
__pycache__/
.pytest_cache/
*.egg-info/
harness/build/
```

- [x] **Step 2: Pin the toolchain**

Create `harness/configs/toolchain.env` with these values:

```bash
PEARL_REPO=https://github.com/pearl-research-labs/pearl.git
PEARL_COMMIT=42dcf7777af880e4de14fe8334b35a76080aa64c
PYTHON_VERSION=3.12
CUDA_VERSION=13.0.3
TORCH_VERSION=2.11.0
UV_VERSION=0.9.30
MICROMAMBA_VERSION=2.10.0-0
```

- [x] **Step 3: Write the environment check first**

`harness/scripts/check_env.sh` sources `env.sh` and exits non-zero unless all of these hold:

```bash
test "$("$ROOT/.venv/bin/python" -c 'import sys; print(sys.prefix)')" = "$ROOT/.venv"
test "$("$ROOT/.venv/bin/python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')" = "3.12"
"$CUDA_HOME/bin/nvcc" --version | grep -q 'release 13\.0'
test -x "$ROOT/.tools/rust/cargo/bin/cargo"
test "$(git -C "$ROOT/.pearl/src" rev-parse HEAD)" = "$(grep '^PEARL_COMMIT=' "$ROOT/harness/configs/toolchain.env" | cut -d= -f2)"
test "$ROOT/.venv" != "/users/clinton_visaya/exp/varena/.venv"
```

Run it. Expected: FAIL because `.venv` and the toolchains do not exist yet.

- [x] **Step 4: Implement `bootstrap.sh` without privileged operations**

The script must:

1. Source `env.sh`; set `ROOT` to the repository root.
2. Download the pinned `uv` release into `.tools/bin` and run `uv python install "$PYTHON_VERSION"` with `UV_PYTHON_INSTALL_DIR="$ROOT/.tools/python"`.
3. Create the dedicated environment with `uv venv --python "$PYTHON_VERSION" "$ROOT/.venv"`.
4. Download the pinned micromamba release into `.tools/bin`, verify its published SHA-256, and create `.tools/cuda` with:

```bash
micromamba create -y -p "$ROOT/.tools/cuda" -c conda-forge --override-channels \
  "cuda-toolkit=$CUDA_VERSION"
```

5. Install rustup with `--no-modify-path`, with `CARGO_HOME` and `RUSTUP_HOME` under `.tools/rust`, and install the stable toolchain.
6. Clone Pearl into `.pearl/src` if absent, check out `$PEARL_COMMIT`, and initialize `miner/pearl-gemm/third_party/cutlass` without initializing unrelated submodules.
7. Put all caches under `.tools/` so repeated runs do not depend on files outside the repository.

The script must contain no `sudo`, `apt`, `docker`, or `podman` calls.

- [x] **Step 5: Run bootstrap and the check**

Run:

```bash
harness/scripts/bootstrap.sh
harness/scripts/check_env.sh
```

Expected: `check_env.sh` exits 0 and prints the resolved paths and versions. Also run `grep -nE 'sudo|apt-get|docker|podman' harness/scripts/bootstrap.sh` and expect no output.

- [x] **Step 6: Commit**

```bash
git add .gitignore harness/configs/toolchain.env harness/scripts/env.sh harness/scripts/bootstrap.sh harness/scripts/check_env.sh
git commit -m "add user-local Pearl benchmark toolchain"
```

---

### Task 2: Build pinned Pearl into `.venv` with gateway imports removed

**Files:**
- Create: `harness/pyproject.toml`
- Create: `harness/src/pouw_bench/__init__.py`
- Create: `harness/src/pouw_bench/pearl_types.py`
- Create: `harness/patches/0001-standalone-imports.patch`
- Create: `harness/scripts/build_pearl.sh`
- Create: `harness/tests/conftest.py`
- Create: `harness/tests/test_pearl_build.py`

**Interfaces:**
- Produces: importable `pearl_gemm`, `pearl_mining`, `miner_base`, and `pouw_bench.pearl_types`.
- Produces: a built CUDA extension for `sm_90a` and a built `py-pearl-mining` binding in `.venv`.
- Produces: local `CommitmentHash`, `OpenedBlockInfo`, `MiningConfiguration`, `PeriodicPattern`, and `MoEBlockInfo` definitions matching the fields used by the patched modules.

- [x] **Step 1: Write the build test**

`harness/tests/test_pearl_build.py` contains:

```python
import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]


def test_harness_uses_repository_venv():
    assert Path(sys.prefix).resolve() == ROOT / ".venv"


def test_gateway_package_is_not_installed():
    assert importlib.util.find_spec("pearl_gateway") is None


def test_pearl_modules_import():
    import miner_base.noisy_gemm  # noqa: F401
    import pearl_gemm  # noqa: F401
    import pearl_mining  # noqa: F401


@pytest.mark.gpu
def test_tiny_execution_imports_cuda_kernel_and_denoises_exactly():
    from pearl_gemm import gemm

    a = torch.randint(-32, 32, (128, 128), dtype=torch.int8, device="cuda")
    b = torch.randint(-32, 32, (128, 128), dtype=torch.int8, device="cuda")
    out = gemm(a, b)
    expected = torch.matmul(a.to(torch.int32), b.to(torch.int32))
    assert torch.equal(out.to(torch.int32), expected)
```

The concrete call signature must be checked against the pinned `pearl_gemm.pearl_gemm_interface.gemm`; adapt only the call, not the assertion.

- [x] **Step 2: Run the test and confirm failure**

Run: `.venv/bin/python -m pytest harness/tests/test_pearl_build.py -v`

Expected: FAIL because `pouw_bench` and Pearl are not installed.

- [x] **Step 3: Add harness packaging and dependencies**

Create `harness/pyproject.toml` for package `pouw-bench`, `requires-python = "==3.12.*"`, with the cu130 PyTorch index and direct dependencies matching Pearl: `torch==2.11.0`, `cuda-python>=13.0,<13.1`, `nvidia-cutlass-dsl>=4.4`, `numpy`, `pydantic>=2.12,<3`, `blake3`, `sortedcontainers`, `ninja`, `setuptools`, `wheel`, `pytest`, `maturin`, and `loguru`. Configure a `gpu` pytest marker.

- [x] **Step 4: Write the standalone import patch and local types**

Copy only the gateway dataclass definitions needed by the selected modules from the pinned `miner/pearl-gateway/src/pearl_gateway/comm/` files into `harness/src/pouw_bench/pearl_types.py`. Record the upstream paths in its module docstring.

Create `harness/patches/0001-standalone-imports.patch` changing only the imports in `miner/miner-base/src/miner_base/noisy_gemm.py`, `structs.py`, `commitment_hash.py`, and any selected proof-construction module that imports `pearl_gateway`, so those imports point at `pouw_bench.pearl_types`. Do not include gateway RPC, client, or loop code.

- [x] **Step 5: Implement `build_pearl.sh`**

The script sources `env.sh`, restores `.pearl/src` to the pinned commit, applies the patch, and then, using the `.venv` interpreter:

1. Installs the harness project and its pinned requirements.
2. Builds and installs `pearl-gemm-build-utils` and `pearl-gemm` from the checkout. `CUDA_HOME` points at `.tools/cuda`; the build uses the pinned CUTLASS submodule.
3. Builds and installs `py-pearl-mining` from the checkout with maturin, which also builds its local `zk-pow` path dependencies.
4. Installs `miner-utils` and installs `miner-base` with `--no-deps` so `pearl-gateway` is not pulled in.

The script must fail if applying the patch changes the resolved Pearl commit or if `pearl_gateway` becomes installed.

- [x] **Step 6: Build and run the tests**

Run:

```bash
harness/scripts/build_pearl.sh
.venv/bin/python -m pytest harness/tests/test_pearl_build.py -v
```

Expected: the first three tests pass; the GPU test passes on the H100 when run with `-m gpu`. If the CUDA extension fails to compile, stop and record the compiler error before writing further adapter code.

- [x] **Step 7: Commit**

```bash
git add harness/pyproject.toml harness/src/pouw_bench/__init__.py harness/src/pouw_bench/pearl_types.py harness/patches harness/scripts/build_pearl.sh harness/tests/conftest.py harness/tests/test_pearl_build.py
git commit -m "build pinned Pearl packages without the gateway"
```

---

### Task 3: Records, workload config, coordinator, and verifier process boundary

**Files:**
- Create: `harness/configs/shapes.json`
- Create: `harness/src/pouw_bench/records.py`
- Create: `harness/src/pouw_bench/config.py`
- Create: `harness/src/pouw_bench/coordinator.py`
- Create: `harness/src/pouw_bench/verifier_process.py`
- Create: `harness/tests/test_records.py`
- Create: `harness/tests/test_config.py`
- Create: `harness/tests/test_coordinator.py`
- Create: `harness/tests/test_verifier_process.py`

**Interfaces:**
- Consumes: nothing from Pearl at runtime; these tests run without a GPU.
- Produces in `records.py`:

```python
HARDEST_TARGET = 0
EASIEST_TARGET = (1 << 256) - 1

@dataclass(frozen=True)
class Shape:
    op: str
    m: int
    k: int
    n: int

@dataclass(frozen=True)
class Job:
    job_id: str
    shape: Shape
    public_inputs: dict[str, Any]
    expect_hit: bool

@dataclass(frozen=True)
class VerificationRequest:
    shape: Shape
    public_inputs: dict[str, Any]
    artifact: dict[str, Any]

@dataclass(frozen=True)
class Verdict:
    accepted: bool
    reason: str

@dataclass(frozen=True)
class VerifierResponse:
    verdict: Verdict
    worker_verify_ms: float | None
    maxrss_bytes: int | None
```

- Produces in `coordinator.py`:

```python
class ProverBackend(Protocol):
    def new_job(self, shape: Shape, *, key: bytes, target: int) -> Job: ...
    def verification_request(self, job: Job, artifact: dict[str, Any]) -> VerificationRequest: ...

class Coordinator:
    def __init__(self, backend: ProverBackend, verify: Callable[[VerificationRequest], VerifierResponse]): ...
    def new_job(self, shape: Shape, *, hit: bool, key: bytes | None = None) -> Job: ...
    def submit_hit(self, job: Job, artifact: dict[str, Any]) -> VerifierResponse: ...
```

- Produces in `config.py`: `load_shapes(path: Path) -> dict`, `iter_shapes(cfg: dict) -> Iterator[Shape]`.
- Produces in `verifier_process.py`: `run_verifier(request, *, argv=None, timeout_s=300.0) -> VerifierResponse`.

- [x] **Step 1: Write the workload config test first**

`harness/tests/test_config.py` asserts:

```python
def test_shapes_match_qwen25_32b_config():
    cfg = load_shapes(ROOT / "harness/configs/shapes.json")
    got = [(o["op"], o["k"], o["n"], o["per_layer"]) for o in cfg["ops"]]
    assert got == [
        ("q_proj", 5120, 5120, 1),
        ("k_proj", 5120, 1024, 1),
        ("v_proj", 5120, 1024, 1),
        ("o_proj", 5120, 5120, 1),
        ("gate_proj", 5120, 27648, 1),
        ("up_proj", 5120, 27648, 1),
        ("down_proj", 27648, 5120, 1),
        ("lm_head", 5120, 152064, 0),
    ]
    assert cfg["m_values"] == [1, 8, 16, 32, 64, 128, 256, 512, 1024]
    assert cfg["layers"] == 64
    assert cfg["lm_head_per_token"] == 1
    assert sum(o["per_layer"] for o in cfg["ops"]) == 7
```

Add a second test that `iter_shapes` yields `8 * 9 = 72` shapes, including `m=1`, and that every dimension is positive. Record in the config the provenance: Qwen2.5-32B-Instruct config dimensions, decode up to 256 from the arena default `max_num_seqs`, and prefill up to 1024 from `VA_TOKCAP` in `exp/varena/scripts/reproduce/reference.env`.

- [x] **Step 2: Write record and coordinator tests first**

`test_records.py` checks canonical JSON round-trips for `Shape`, `VerificationRequest`, and `Verdict`, rejects non-positive shape dimensions, and checks JSON output is stable across key orderings.

`test_coordinator.py` uses a fake backend and verifier to assert:

- a miss job receives target `0`, a hit job receives `2**256 - 1`, and omitted keys are fresh 32-byte values;
- a supplied key is passed through unchanged;
- `submit_hit` sends exactly the backend-built request and does not expose `expect_hit` to the verifier;
- verifier rejection is returned unchanged rather than raised.

`test_verifier_process.py` runs tiny Python worker commands and asserts: valid JSON succeeds; a non-zero exit, malformed JSON, missing fields, and timeout all return `Verdict(accepted=False, ...)`; no test treats a failed worker as acceptance.

Run: `.venv/bin/python -m pytest harness/tests/test_records.py harness/tests/test_config.py harness/tests/test_coordinator.py harness/tests/test_verifier_process.py -v`

Expected: FAIL because the modules and config do not exist.

- [x] **Step 3: Implement records, config, and coordinator**

Implement the interfaces above. Serialization uses UTF-8 JSON with sorted keys and compact separators. Records hold only JSON values; tensors and bytes never enter `public_inputs` or `artifact`.

`Coordinator.new_job` computes targets from `hit`, calls `backend.new_job`, and creates UUID4 job IDs. `submit_hit` builds the request through the backend and delegates to the injected verifier.

- [x] **Step 4: Implement the verifier subprocess client**

Default `argv` is `[sys.executable, "-m", "pouw_bench.verify_worker"]`. Send `VerificationRequest` JSON on stdin and read one JSON object containing `verdict`, optional `worker_verify_ms`, and optional `maxrss_bytes`. Convert every timeout, non-zero exit, invalid JSON, or schema mismatch into a rejected `VerifierResponse`; preserve stdout/stderr detail in `reason` but never include unbounded output.

- [x] **Step 5: Run the tests**

Run the Step 2 command. Expected: all pass without CUDA.

- [x] **Step 6: Commit**

```bash
git add harness/configs/shapes.json harness/src/pouw_bench/records.py harness/src/pouw_bench/config.py harness/src/pouw_bench/coordinator.py harness/src/pouw_bench/verifier_process.py harness/tests/test_records.py harness/tests/test_config.py harness/tests/test_coordinator.py harness/tests/test_verifier_process.py
git commit -m "add harness records coordinator and verifier boundary"
```

---

### Task 4: Pearl backend for L0, L1, and L2

**Files:**
- Create: `harness/src/pouw_bench/pearl_backend.py`
- Create: `harness/tests/test_pearl_backend.py`

**Interfaces:**
- Consumes: `Shape`, `Job`, target constants from `records.py`; Pearl modules built in Task 2.
- Produces:

```python
@dataclass
class StageResult:
    status: Literal["ok", "unsupported", "error", "blocked"]
    artifact: Any = None
    detail: str = ""
    substage_ms: dict[str, float] = field(default_factory=dict)

class PearlBackend:
    def new_job(self, shape: Shape, *, key: bytes, target: int) -> Job: ...
    def prepare(self, job: Job) -> None: ...
    def reference_output(self, job: Job) -> torch.Tensor: ...
    def run_l0_int8(self, job: Job) -> StageResult: ...
    def run_l0_bf16(self, job: Job) -> StageResult: ...
    def run_l1_commit(self, job: Job) -> StageResult: ...
    def run_l1_tensor_hash(self, job: Job) -> StageResult: ...
    def run_l1_noise(self, job: Job) -> StageResult: ...
    def run_l2(self, job: Job) -> StageResult: ...
```

Every `run_*` method returns its result and artifact; it does not write files or time wall-clock duration. `L2` uses the pinned Pearl `NoisyGemm` path and includes denoising, transcript construction, and target checking. `substage_ms` may contain only timings the backend itself measured around distinct calls; absent keys mean "not separately exposed", not zero.

- [x] **Step 1: Write the backend tests first**

`harness/tests/test_pearl_backend.py` (all execution tests marked `gpu`) asserts:

```python
def test_l0_and_l2_match_exact_gemm(backend):
    shape = Shape(op="tiny", m=128, k=256, n=128)
    job = backend.new_job(shape, key=b"\x11" * 32, target=HARDEST_TARGET)
    backend.prepare(job)
    expected = backend.reference_output(job)
    l0 = backend.run_l0_int8(job)
    l2 = backend.run_l2(job)
    assert l0.status == l2.status == "ok"
    assert torch.equal(l0.artifact.output, expected)
    assert torch.equal(l2.artifact.output, expected)


def test_randomized_key_changes_transcript_and_still_denoises(backend):
    shape = Shape(op="tiny", m=128, k=256, n=128)
    jobs = [backend.new_job(shape, key=bytes([k]) * 32, target=HARDEST_TARGET) for k in (17, 18)]
    for job in jobs:
        backend.prepare(job)
    results = [backend.run_l2(job) for job in jobs]
    assert all(r.artifact.output.equal(backend.reference_output(j)) for r, j in zip(results, jobs))
    assert results[0].artifact.transcript != results[1].artifact.transcript
```

Also test: invalid key length and out-of-range target raise `ValueError`; a Pearl validation rejection on a positive but unsupported shape is returned as `unsupported`, while an unexpected runtime failure is returned as `error` (use a monkeypatched pinned call to produce each failure deterministically); `L0_bf16` produces the context result without being used as the utilization baseline; every L1 method returns `ok` on the tiny shape and exposes no noised GEMM artifact.

- [x] **Step 2: Run the tests and confirm failure**

Run: `.venv/bin/python -m pytest harness/tests/test_pearl_backend.py -v`

Expected: FAIL because `PearlBackend` does not exist.

- [x] **Step 3: Implement job creation and operand handling**

Use synthetic int8 operands within Pearl's accepted range, derived from a domain-separated `blake3` stream keyed by the job key and shape so a fixed key gives identical operands across repeats. Compute the Pearl commitments with the pinned commitment/hash path and put only JSON-safe public values into `Job.public_inputs`; keep tensors in a backend cache keyed by job ID.

`reference_output` computes the exact int32 product of the same int8 operands. `prepare` allocates the persistent operands, commitments, and any reusable buffers; all nanosecond/byte measurement happens outside this method.

- [x] **Step 4: Implement each rung with Pearl calls**

- L0 int8 calls Pearl's plain int8 GEMM kernel.
- L0 bf16 calls stock PyTorch bf16 GEMM on the same shape for context only.
- L1 commit measures commitment construction for the committed matrices; L1 tensor hash measures the hash path; L1 noise measures noise-factor generation. Use the actual pinned functions, not reimplementations.
- L2 calls Pearl's full `NoisyGemm.noisy_gemm` path once with the job's target, denoises to the int32 result, and returns the output plus the transcript and, on a hit, opened information. Do not substitute our own orchestration for this call.

Catch expected Pearl validation failures for unsupported shapes and return `StageResult(status="unsupported", detail=...)`; let unexpected failures become `error`. Release tensors created for a failed job.

- [x] **Step 5: Run the tests**

First run the non-GPU collection check: `.venv/bin/python -m pytest harness/tests/test_pearl_backend.py -v` (GPU tests skip).
Then run: `.venv/bin/python -m pytest harness/tests/test_pearl_backend.py -v -m gpu`

Expected: all pass on the H100.

- [x] **Step 6: Commit**

```bash
git add harness/src/pouw_bench/pearl_backend.py harness/tests/test_pearl_backend.py
git commit -m "add Pearl backend for L0 through L2"
```

---

### Task 5: L3 proof generation, standalone verifier, and fixture fallback

**Files:**
- Modify: `harness/src/pouw_bench/pearl_backend.py`
- Create: `harness/src/pouw_bench/verify_worker.py`
- Create: `harness/src/pouw_bench/fixture_proof.py`
- Create: `harness/tests/test_pearl_l3.py`
- Create: `harness/tests/test_verifier_negative.py`

**Interfaces:**
- Consumes: `VerificationRequest`, `Verdict`, `VerifierResponse`; `StageResult`, `PearlBackend` from Task 4.
- Produces on `PearlBackend`:

```python
def run_l3_prove(self, job: Job, l2_result: StageResult) -> StageResult: ...
def verification_request(self, job: Job, l3_result: StageResult) -> VerificationRequest: ...
def verify(self, request: VerificationRequest) -> Verdict: ...
```

- Produces: `python -m pouw_bench.verify_worker`, which reads one `VerificationRequest` from stdin, calls `PearlBackend.verify`, and writes one `VerifierResponse` JSON object to stdout with `verdict`, `worker_verify_ms`, and `maxrss_bytes`.
- Produces fallback `fixture_proof.verify_fixture() -> tuple[Verdict, int, float]`, returning verdict, proof size in bytes, and host verification milliseconds for the pinned checked-in ZK fixture.

- [x] **Step 1: Write the L3 and verifier tests first**

`test_pearl_l3.py` creates a small forced-hit job (easiest target), runs L2, generates the proof, builds the verification request, and runs the real worker as a subprocess. It asserts the valid request is accepted and the proof is non-empty.

`test_verifier_negative.py` asserts rejection for each independent mutation:

- wrong output in the artifact;
- tampered Merkle opening;
- target changed to a value the transcript does not meet;
- proof checked against a different job/public input;
- proof bytes truncated or modified.

Each negative test starts from the valid forced-hit request and changes only its named field. A test also asserts that if proof generation raises or is unavailable, `run_l3_prove` returns `blocked` with the error preserved and no proof-sized artifact.

- [x] **Step 2: Run the tests and confirm failure**

Run: `.venv/bin/python -m pytest harness/tests/test_pearl_l3.py harness/tests/test_verifier_negative.py -v -m gpu`

Expected: FAIL because L3 and the worker do not exist.

- [x] **Step 3: Implement proof generation and the verifier**

Use the pinned Python bindings and proof helpers to construct the plain proof from the opened block, generate the ZK proof, and verify it. Pick the certificate/proof version that the pinned bindings expose end to end and record that choice in the artifact metadata. The verifier must perform all of these checks itself from `VerificationRequest` public data and artifact data, in a fresh process, without calling the prover or rerunning the GEMM:

1. shape and public-input schema;
2. target met by the transcript hash under the job key;
3. Merkle openings consistent with the committed matrices and dimensions;
4. ZK proof valid for those public inputs;
5. decoded output consistent with the proven result.

Convert all binding/deserialization errors to a rejection verdict with a short reason. The worker adds its own `verify_ms` measured around `verify()` and `ru_maxrss` from `resource.getrusage(RUSAGE_SELF)`.

- [x] **Step 4: Implement the fixture fallback only if Step 3 cannot be completed**

Do not weaken the verifier tests to pass with less checking. If the generated proof path cannot be built independently of the node/gateway, record the blocking error and implement `verify_fixture` using the committed fixtures under `.pearl/src/zk-pow/src/v2/fixtures/` and the pinned verifier function. The fixture result is labelled with its own fixed dimensions and proof size; it is never reported as the Qwen shape's proof.

- [x] **Step 5: Run the tests**

Run: `.venv/bin/python -m pytest harness/tests/test_pearl_l3.py harness/tests/test_verifier_negative.py -v -m gpu`

Expected: all generated-proof tests pass, or the proof tests are skipped with an explicit blocker and fixture verification passes instead.

- [x] **Step 6: Commit**

```bash
git add harness/src/pouw_bench/pearl_backend.py harness/src/pouw_bench/verify_worker.py harness/src/pouw_bench/fixture_proof.py harness/tests/test_pearl_l3.py harness/tests/test_verifier_negative.py
git commit -m "add L3 proof path and standalone verifier"
```

---

### Task 6: Timed benchmark runner and calibration

**Files:**
- Create: `harness/configs/experiment.json`
- Create: `harness/src/pouw_bench/timing.py`
- Create: `harness/src/pouw_bench/runner.py`
- Create: `harness/tests/test_timing.py`
- Create: `harness/tests/test_runner.py`

**Interfaces:**
- Consumes: `PearlBackend`, `Coordinator`, config loaders, `run_verifier`.
- Produces in `timing.py`: `timed(fn, *, cuda: bool) -> TimedResult`, `memory_snapshot() -> dict[str, int]`, and `gpu_identity() -> dict[str, Any]`.
- Produces in `runner.py`: `collect_metadata(...) -> dict`, `run_experiment(config_path, out_dir, *, resume=True) -> None`, `load_samples(path) -> list[SampleRecord]`.
- Produces run files: `metadata.json`, `samples.jsonl`, and `run.log`.

`experiment.json` fixes:

```json
{
  "fixed_key_hex": "1111111111111111111111111111111111111111111111111111111111111111",
  "warmup_repeats": 5,
  "measured_repeats": 20,
  "l3_m_values": [64],
  "l3_repeats": 1,
  "calibration_shapes": [[4096, 4096, 4096], [8192, 8192, 8192], [12288, 12288, 12288]],
  "hit_rates": [1e-9, 1e-6, 1e-4]
}
```

- [x] **Step 1: Write timing and runner tests first**

`test_timing.py` asserts host timing with `time.sleep(0.002)` reports at least 2 ms, and, on GPU, a bracketed PyTorch operation reports positive GPU and host times after synchronization. `memory_snapshot()` returns non-negative integer byte counts with the keys `allocated`, `reserved`, `max_allocated`, `max_reserved`.

`test_runner.py` uses a fake backend and temporary directory to assert:

- `metadata.json` contains schema version, run ID, UTC start time, git commit, Pearl commit, lock/config hashes, GPU identity, Python/Torch/CUDA/Rust versions, and the proof mode;
- warmups and timed repeats get distinct `phase` values and identical fixed keys within a shape;
- an exception from any stage becomes an `error` record and later shapes still run;
- an `unsupported` result is written and not retried in the same run;
- forced-hit L3 records are written after, and never counted as part of, L2 records;
- resuming ignores an unterminated final JSONL line and skips already completed `(stage, shape, repeat)` keys.

- [x] **Step 2: Run the tests and confirm failure**

Run: `.venv/bin/python -m pytest harness/tests/test_timing.py harness/tests/test_runner.py -v`

Expected: FAIL because the modules do not exist.

- [x] **Step 3: Implement timing, memory, and metadata**

`timed` measures host time with `perf_counter_ns`. When `cuda=True`, it synchronizes before recording a start event, synchronizes after recording the end event, and returns GPU milliseconds from elapsed time; host time covers the full bracketed call including synchronization. For `cuda=False`, `gpu_ms` is `None`.

`memory_snapshot` uses the PyTorch CUDA allocator's live, reserved, and peak counters. The runner resets peaks immediately before each timed stage, records persistent memory after `prepare`, and records peak/transient memory after the stage. `gpu_identity` records `nvidia-smi` name, UUID, driver, max SM clock, power limit, and any other compute processes at run start.

- [x] **Step 4: Implement the runner loop**

For each shape from `iter_shapes`:

1. Create a miss job with the fixed key and target `HARDEST_TARGET`; call `prepare`.
2. Run the correctness gate and compare both L0 int8 and denoised L2 output with `reference_output`. A mismatch is an `error`; skip timings for that shape.
3. Time `L1_commit` once as setup.
4. For the remaining stages (`L0_int8`, `L0_bf16`, `L1_tensor_hash`, `L1_noise`, `L2`), run the configured warmups and measured repeats. Each stage call is bracketed by `timed` and memory capture; write a sample after each call with flush and `fsync`.
5. If a stage reports `unsupported`, write that once for the shape/stage and stop retrying that stage. If it raises, write an `error` record and continue to the next stage/shape.

Calibration uses the same miss-job path with `op="calibration"` and the square calibration shapes, timing plain Pearl int8 GEMM only.

After the steady-state sweep, run L3 separately: for each op at each configured `l3_m` value, create an easiest-target job, run the correctness gate and one L2 result, generate the proof with host timing, build the verification request, and call `run_verifier` as a subprocess. Record `L3_prove` with proof size and `L3_verify` with parent host time, worker verification time, and verifier RSS. Never feed these timings back into L2 aggregation. If proof generation is blocked, write the blocked record and, when available, run the labelled fixture verification.

- [x] **Step 5: Run the tests**

Run the Step 2 command, then run the GPU-timed helper test with `-m gpu`.

Expected: all pass; the fake-backend tests exercise errors, unsupported shapes, resume, and L3 separation without a GPU.

- [x] **Step 6: Commit**

```bash
git add harness/configs/experiment.json harness/src/pouw_bench/timing.py harness/src/pouw_bench/runner.py harness/tests/test_timing.py harness/tests/test_runner.py
git commit -m "add timed benchmark runner and calibration"
```

---

### Task 7: Summary, extrapolation, and validity checks

**Files:**
- Create: `harness/src/pouw_bench/report.py`
- Create: `harness/tests/test_report.py`
- Create: `results/README.md`

**Interfaces:**
- Consumes: `results/<run_id>/samples.jsonl` and `metadata.json`.
- Produces: `results/<run_id>/summary.csv`, `results/<run_id>/summary.md`, and `validate_run(run_dir) -> list[str]` (empty list means valid).
- Produces helper functions `median_ms(records) -> float | None`, `throughput_tops(m, k, n, ms) -> float`, `ratio(l2_ms, l0_ms) -> float | None`, `amortized_ms(l2_ms, l3_prove_ms, l3_verify_ms, hit_rate) -> float`, and `per_token_ms(...) -> dict[str, float]`.

- [x] **Step 1: Write report tests first**

`test_report.py` uses synthetic sample records to assert:

```python
assert median_ms([warmup, timed(10.0), timed(14.0), error]) == 12.0
assert throughput_tops(4096, 4096, 4096, 1.0) == pytest.approx(2 * 4096**3 / 1e12)
assert ratio(15.0, 10.0) == pytest.approx(1.5)
assert amortized_ms(10.0, 1000.0, 20.0, 1e-6) == pytest.approx(10.00102)
```

Further tests assert:

- summary uses only `phase == "timed"` and `status == "ok"`, and reports count, median, p10, p90, min, and max;
- a missing L0 or blocked L3 yields a blank ratio/percentage rather than zero;
- per-token extrapolation sums 7 GEMMs per layer across 64 layers plus one LM-head GEMM, with values labelled as extrapolation from GEMM timings;
- generated Markdown labels effective throughput, separately reports verifier time, and contains no claim of serving overhead or verified inference;
- `validate_run` reports missing metadata fields, duplicate sample keys, any L3 time inside L2, and any accepted verifier response produced by a failed process.

- [x] **Step 2: Run the tests and confirm failure**

Run: `.venv/bin/python -m pytest harness/tests/test_report.py -v`

Expected: FAIL because `report.py` does not exist.

- [x] **Step 3: Implement summaries and the report writer**

Group valid timed samples by shape and stage. Write `summary.csv` with one row per `(op, m, k, n, stage)` containing n, median/p10/p90/min/max milliseconds, throughput and percentage of the calibrated Pearl int8 peak where meaningful, and status. Compute peak from the calibration records on the same run and build; do not read a vendor peak.

`summary.md` must contain the cost ladder per shape, the L2/L0 ratios, effective throughput against measured peak, persistent versus transient memory, setup versus per-job cost, and L3 proof size/prover/verifier numbers. Include a clearly separated amortized table for the configured hypothetical hit rates and a per-token extrapolation section. Label the bf16 GEMM as context only.

- [x] **Step 4: Implement the validity check and results README**

`validate_run` enforces the experiment's validity checklist mechanically: metadata completeness, every configured shape represented by at least one terminal status, no mislabeled proof work, no steady-state average including forced hits, and all utilization denominators from the same run. `results/README.md` describes the run directory contents and that raw files and the note are kept while proof binaries are not.

- [x] **Step 5: Run the tests**

Run the Step 2 command. Expected: all pass.

- [x] **Step 6: Commit**

```bash
git add harness/src/pouw_bench/report.py harness/tests/test_report.py results/README.md
git commit -m "add experiment reporting and validity checks"
```

---

### Task 8: Run the experiment and write the results note

**Files:**
- Create: `harness/scripts/run_experiment.sh`
- Create: `harness/src/pouw_bench/__main__.py`
- Create: `results/<run-id>/metadata.json` (generated)
- Create: `results/<run-id>/samples.jsonl` (generated)
- Create: `results/<run-id>/summary.csv` (generated)
- Create: `results/<run-id>/summary.md` (generated)
- Create: `results/<run-id>/NOTE.md`

**Interfaces:**
- Consumes: everything above.
- Produces: `python -m pouw_bench run --out results/<run-id> [--resume]` and `python -m pouw_bench report --run results/<run-id>`.

- [x] **Step 1: Add CLI and wrapper**

`run_experiment.sh` sources `env.sh`, checks GPU identity, requires the H100 NVL, and invokes `python -m pouw_bench run`. The CLI exposes `run`, `report`, and `validate` subcommands; `run` accepts `--out`, `--config`, and `--resume`. A no-other-workload check records current compute processes and aborts before timing if another process is using the GPU.

- [x] **Step 2: Run preflight checks**

Run:

```bash
harness/scripts/check_env.sh
.venv/bin/python -m pytest harness/tests -v
nvidia-smi --query-gpu=name,memory.total,driver_version,clocks.max.sm,power.limit --format=csv
```

Expected: environment check passes; non-GPU tests pass; GPU tests pass; GPU is the H100 NVL and has no other compute processes.

Do a one-shape smoke run into a temporary ignored directory using the existing `run` command, and confirm `metadata.json`, `samples.jsonl`, and a report are produced before starting the full run.

- [x] **Step 3: Run the full experiment**

Choose a run ID such as `2026-12-15-h100-nvl` and run:

```bash
harness/scripts/run_experiment.sh --out results/2026-12-15-h100-nvl
.venv/bin/python -m pouw_bench validate --run results/2026-12-15-h100-nvl
.venv/bin/python -m pouw_bench report --run results/2026-12-15-h100-nvl
```

If the run is interrupted, rerun the same command with `--resume`. Do not delete error or unsupported records to make the sweep look complete.

- [x] **Step 4: Inspect gaps before interpreting**

Check every configured shape has a terminal status. For each unsupported shape, confirm it is recorded as `unsupported` with Pearl's message rather than silently omitted. For L3, distinguish generated proofs from fixture verification and record the certificate/proof version. Re-run only failed stages if a transient failure is suspected, keeping both attempt records.

- [x] **Step 5: Write `NOTE.md`**

State the Pearl commit, exact commands, entry point, hardware, driver, CUDA, Torch, Python, Rust, and proof mode. Summarize where time and memory go on the ladder, supported shapes, ratios to L0 and measured peak, forced-hit proof cost, and the extrapolated per-token cost with its assumptions. Include the decision paragraph from the spec: whether a same-GPU co-residency experiment is warranted, needs a different design, or whether proof generation was blocked. Explicitly say the numbers are not serving overhead, arena slack, or verified inference.

- [x] **Step 6: Commit the harness, scripts, and results note**

Do not commit proof binaries or raw profiles. Commit the generated raw JSONL, summary files, metadata, and note:

```bash
git add harness/scripts/run_experiment.sh harness/src/pouw_bench/__main__.py results/2026-12-15-h100-nvl
git commit -m "run standalone Pearl PoUW cost experiment on H100"
```

Confirm with `git -C . status --short` and a check that `exp/varena` is unchanged.

---

## Plan self-check

- Spec coverage: environment/pinning (Tasks 1–2), extracted arithmetic and local chain replacement (Tasks 3–5), workloads and cost ladder (Tasks 4, 6), procedure and forced-hit separation (Tasks 5–6), measurements and extrapolation (Tasks 7–8), validity checks and stored results (Tasks 7–8).
- No step requires root, `sudo`, Docker, or a shared toolchain; all installs are under ignored repository directories and the dedicated `.venv`.
- The harness verifies through a fresh process and never treats a crash, timeout, malformed response, or failed proof as acceptance.
- Proof generation is isolated from the steady-state L2 records, and the fallback is labelled as fixture verification.
