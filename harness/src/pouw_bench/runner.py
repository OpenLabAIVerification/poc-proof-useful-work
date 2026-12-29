"""Timed benchmark runner, metadata collection, and resumable JSONL samples."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from .config import iter_shapes, load_shapes
from .records import (
    EASIEST_TARGET,
    HARDEST_TARGET,
    Job,
    Shape,
    Verdict,
    canonical_json,
)
from .timing import gpu_identity, memory_snapshot, timed

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SHAPES_PATH = ROOT / "harness" / "configs" / "shapes.json"
UV_LOCK_PATH = ROOT / "harness" / "uv.lock"
TOOLCHAIN_ENV_PATH = ROOT / "harness" / "configs" / "toolchain.env"
PEARL_SRC = ROOT / ".pearl" / "src"

PROOF_MODE = "zk_v3_dense"
FIXTURE_SHAPE = Shape(op="fixture_v2_stark_proof", m=6144, k=2048, n=4096)

TIMED_STAGES: tuple[tuple[str, str, bool], ...] = (
    ("L0_int8", "run_l0_int8", True),
    ("L0_bf16", "run_l0_bf16", True),
    ("L1_tensor_hash", "run_l1_tensor_hash", False),
    ("L1_noise", "run_l1_noise", False),
    ("L2", "run_l2", False),
)
CALIBRATION_STAGE = ("L0_int8", "run_l0_int8", True)
SETUP_STAGE = ("L1_commit", "run_l1_commit", False)


@dataclass(frozen=True)
class SampleRecord:
    stage: str
    shape: Shape
    repeat: int
    phase: str
    status: str
    host_ms: float | None
    gpu_ms: float | None
    detail: str = ""
    key_hex: str | None = None
    memory: dict[str, int] | None = None
    info: dict[str, Any] = field(default_factory=dict)


def _require_finite_or_none(value: Any, name: str) -> float | None:
    if value is None:
        return None
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a non-negative finite number or null")
    return float(value)


def _record_from_dict(data: Any) -> SampleRecord:
    if not isinstance(data, dict):
        raise ValueError("sample record must be a JSON object")
    for key in ("stage", "shape", "repeat", "phase", "status"):
        if key not in data:
            raise ValueError(f"sample record missing field: {key}")
    stage = data["stage"]
    phase = data["phase"]
    status = data["status"]
    if not isinstance(stage, str) or not stage:
        raise ValueError("sample stage must be a non-empty string")
    if not isinstance(phase, str) or not phase:
        raise ValueError("sample phase must be a non-empty string")
    if not isinstance(status, str) or not status:
        raise ValueError("sample status must be a non-empty string")
    repeat = data["repeat"]
    if isinstance(repeat, bool) or not isinstance(repeat, int):
        raise ValueError("sample repeat must be an integer")
    shape = Shape.from_dict(data["shape"])
    detail = data.get("detail", "")
    if not isinstance(detail, str):
        raise ValueError("sample detail must be a string")
    key_hex = data.get("key_hex")
    if key_hex is not None and not isinstance(key_hex, str):
        raise ValueError("sample key_hex must be a string or null")
    memory = data.get("memory")
    if memory is not None:
        if not isinstance(memory, dict):
            raise ValueError("sample memory must be an object or null")
        for key, value in memory.items():
            if (
                not isinstance(key, str)
                or isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError("sample memory entries must be non-negative integers")
    info = data.get("info", {})
    if not isinstance(info, dict):
        raise ValueError("sample info must be an object")
    return SampleRecord(
        stage=stage,
        shape=shape,
        repeat=repeat,
        phase=phase,
        status=status,
        host_ms=_require_finite_or_none(data.get("host_ms"), "host_ms"),
        gpu_ms=_require_finite_or_none(data.get("gpu_ms"), "gpu_ms"),
        detail=detail,
        key_hex=key_hex,
        memory=memory,
        info=info,
    )


def load_samples(path: Path) -> list[SampleRecord]:
    """Load complete JSONL sample lines, ignoring an unterminated final line."""
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines = lines[:-1]
    records: list[SampleRecord] = []
    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at line {line_number}: {exc}") from exc
        records.append(_record_from_dict(data))
    return records


def _truncate_unterminated(path: Path) -> None:
    if not path.exists():
        return
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return
    last_newline = data.rfind(b"\n")
    cut = last_newline + 1 if last_newline >= 0 else 0
    with path.open("r+b") as handle:
        handle.truncate(cut)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _command_output(command: list[str], cwd: Path | None = None) -> str | None:
    try:
        completed = subprocess.run(
            command,
            cwd=None if cwd is None else str(cwd),
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    output = completed.stdout.strip()
    return output or None


def _pearl_commit() -> str | None:
    commit = _command_output(["git", "rev-parse", "HEAD"], cwd=PEARL_SRC)
    if commit:
        return commit
    if TOOLCHAIN_ENV_PATH.exists():
        for line in TOOLCHAIN_ENV_PATH.read_text(encoding="utf-8").splitlines():
            if line.startswith("PEARL_COMMIT="):
                return line.split("=", 1)[1].strip()
    return None


def _cuda_toolkit_version() -> str | None:
    output = _command_output(["nvcc", "--version"])
    if not output:
        return None
    match = re.search(r"release\s+([0-9.]+)", output)
    return match.group(1) if match else output.splitlines()[-1].strip()


def _rust_version() -> str | None:
    output = _command_output(["rustc", "--version"])
    if not output:
        return None
    return output.splitlines()[0].strip()


def collect_metadata(
    out_dir: Path,
    config_path: Path,
    shapes_path: Path | None = None,
    *,
    config: dict[str, Any] | None = None,
    shapes_config: dict[str, Any] | None = None,
    gpu_identity_fn: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Collect immutable run metadata for the experiment directory."""
    out_dir = Path(out_dir)
    config_path = Path(config_path)
    shapes_path = Path(shapes_path) if shapes_path is not None else DEFAULT_SHAPES_PATH
    if config is None:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    if shapes_config is None:
        shapes_config = load_shapes(shapes_path)
    if gpu_identity_fn is None:
        gpu_identity_fn = gpu_identity

    return {
        "schema_version": 1,
        "run_id": out_dir.name,
        "started_utc": datetime.now(UTC)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        "git_commit": _command_output(["git", "rev-parse", "HEAD"], cwd=ROOT),
        "pearl_commit": _pearl_commit(),
        "uv_lock_sha256": _sha256_file(UV_LOCK_PATH),
        "config_sha256": _sha256_file(config_path),
        "shapes_sha256": _sha256_file(shapes_path),
        "toolchain_sha256": _sha256_file(TOOLCHAIN_ENV_PATH),
        "shapes_config": shapes_config,
        "gpu": gpu_identity_fn(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cuda_toolkit": _cuda_toolkit_version(),
            "rustc": _rust_version(),
        },
        "proof_mode": PROOF_MODE,
        "experiment_config": config,
    }


def _outputs_equal(left: Any, right: Any) -> bool:
    if left is right:
        return True
    try:
        if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
            return bool(torch.equal(left, right))
    except Exception:
        pass
    try:
        if hasattr(left, "tolist"):
            left = left.tolist()
        if hasattr(right, "tolist"):
            right = right.tolist()
        return bool(left == right)
    except Exception:
        return False


def _reset_cuda_peaks() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


class _Recorder:
    def __init__(
        self,
        samples_path: Path,
        log_path: Path,
        records: list[SampleRecord],
        *,
        resume: bool,
    ) -> None:
        self.samples_path = Path(samples_path)
        self.log_path = Path(log_path)
        self.records = list(records)
        mode = "a" if resume else "w"
        self._samples = self.samples_path.open(mode, encoding="utf-8")
        self._log = self.log_path.open(mode, encoding="utf-8")
        self.keys: set[tuple[str, Shape, int]] = {
            (record.stage, record.shape, record.repeat) for record in self.records
        }
        self.unsupported: set[tuple[str, Shape]] = {
            (record.stage, record.shape)
            for record in self.records
            if record.status == "unsupported"
        }

    def close(self) -> None:
        self._samples.close()
        self._log.close()

    def log(self, message: str) -> None:
        stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._log.write(f"{stamp} {message}\n")
        self._log.flush()

    def write(self, record: SampleRecord) -> None:
        self._samples.write(canonical_json(record) + "\n")
        self._samples.flush()
        os.fsync(self._samples.fileno())
        self.records.append(record)
        self.keys.add((record.stage, record.shape, record.repeat))
        if record.status == "unsupported":
            self.unsupported.add((record.stage, record.shape))
        self.log(
            f"{record.stage} {record.shape.op} m={record.shape.m} k={record.shape.k} "
            f"n={record.shape.n} repeat={record.repeat} phase={record.phase} "
            f"status={record.status}"
        )


def _make_record(
    *,
    stage: str,
    shape: Shape,
    repeat: int,
    phase: str,
    status: str,
    key_hex: str,
    host_ms: float | None = None,
    gpu_ms: float | None = None,
    detail: str = "",
    memory: dict[str, int] | None = None,
    info: dict[str, Any] | None = None,
) -> SampleRecord:
    return SampleRecord(
        stage=stage,
        shape=shape,
        repeat=repeat,
        phase=phase,
        status=status,
        host_ms=host_ms,
        gpu_ms=gpu_ms,
        detail=detail,
        key_hex=key_hex,
        memory=memory,
        info=dict(info or {}),
    )


def _repeats_for(config: dict[str, Any]) -> tuple[int, int, int]:
    warmup = config.get("warmup_repeats")
    measured = config.get("measured_repeats")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("warmup_repeats must be a non-negative integer")
    if isinstance(measured, bool) or not isinstance(measured, int) or measured < 1:
        raise ValueError("measured_repeats must be a positive integer")
    return warmup, measured, warmup + measured


def _stage_complete(
    recorder: _Recorder,
    stage: str,
    shape: Shape,
    config: dict[str, Any],
    *,
    require_setup: bool = True,
) -> bool:
    warmup, measured, total = _repeats_for(config)
    if require_setup and ("L1_commit", shape, 0) not in recorder.keys:
        return False
    if (stage, shape) in recorder.unsupported:
        return True
    for repeat in range(total):
        if (stage, shape, repeat) not in recorder.keys:
            return False
    return True


def _shape_complete(
    recorder: _Recorder, shape: Shape, config: dict[str, Any]
) -> bool:
    if ("L1_commit", shape, 0) not in recorder.keys:
        return False
    for stage, _method, _cuda in TIMED_STAGES:
        if not _stage_complete(
            recorder, stage, shape, config, require_setup=False
        ):
            return False
    return True


def _run_stage_once(
    recorder: _Recorder,
    backend: Any,
    job: Job,
    *,
    stage: str,
    method: str,
    use_cuda: bool,
    phase: str,
    repeat: int,
    config: dict[str, Any],
    key_hex: str,
    persistent_memory: dict[str, int] | None = None,
) -> tuple[str, float | None, float | None]:
    """Run one stage call and write its sample record.

    Returns ``(status, host_ms, gpu_ms)`` where status is the record status or
    ``"stopped"`` when the stage should not be retried.
    """
    cuda_flag = bool(use_cuda and torch.cuda.is_available())
    _reset_cuda_peaks()
    try:
        timed_result = timed(
            lambda: getattr(backend, method)(job),
            cuda=cuda_flag,
        )
    except Exception as exc:
        recorder.write(
            _make_record(
                stage=stage,
                shape=job.shape,
                repeat=repeat,
                phase=phase,
                status="error",
                key_hex=key_hex,
                detail=f"{stage}: {type(exc).__name__}: {exc}",
                info={"job_id": job.job_id},
            )
        )
        return "stopped", None, None

    result = timed_result.value
    mem = memory_snapshot()
    host_ms = float(timed_result.host_ms)
    gpu_ms = (
        float(timed_result.gpu_ms)
        if timed_result.gpu_ms is not None
        else None
    )
    if result.status == "ok":
        info: dict[str, Any] = {"job_id": job.job_id}
        if result.substage_ms:
            info["substage_ms"] = dict(result.substage_ms)
        if persistent_memory is not None:
            info["persistent_memory"] = persistent_memory
        recorder.write(
            _make_record(
                stage=stage,
                shape=job.shape,
                repeat=repeat,
                phase=phase,
                status="ok",
                key_hex=key_hex,
                host_ms=host_ms,
                gpu_ms=gpu_ms,
                detail=result.detail,
                memory=mem,
                info=info,
            )
        )
        return "ok", host_ms, gpu_ms

    status = result.status if result.status in {"unsupported", "error", "blocked"} else "error"
    recorder.write(
        _make_record(
            stage=stage,
            shape=job.shape,
            repeat=repeat,
            phase=phase,
            status=status,
            key_hex=key_hex,
            host_ms=host_ms,
            gpu_ms=gpu_ms,
            detail=result.detail,
            memory=mem,
            info={"job_id": job.job_id},
        )
    )
    return "stopped", host_ms, gpu_ms


def _run_correctness_gate(
    recorder: _Recorder,
    backend: Any,
    job: Job,
    *,
    key_hex: str,
    gate_stages: tuple[tuple[str, str], ...] = (
        ("L0_int8", "run_l0_int8"),
        ("L2", "run_l2"),
    ),
) -> tuple[bool, set[str]]:
    """Gate a shape against the reference output; returns (ok, skip stages)."""
    skip_stages: set[str] = set()
    try:
        expected = backend.reference_output(job)
    except Exception as exc:
        recorder.write(
            _make_record(
                stage="correctness_gate",
                shape=job.shape,
                repeat=0,
                phase="gate",
                status="error",
                key_hex=key_hex,
                detail=f"reference_output: {type(exc).__name__}: {exc}",
            )
        )
        return False, skip_stages

    for stage, method in gate_stages:
        if (stage, job.shape) in recorder.unsupported:
            skip_stages.add(stage)
            continue
        try:
            result = getattr(backend, method)(job)
        except Exception as exc:
            recorder.write(
                _make_record(
                    stage=stage,
                    shape=job.shape,
                    repeat=0,
                    phase="gate",
                    status="error",
                    key_hex=key_hex,
                    detail=f"{stage}: {type(exc).__name__}: {exc}",
                    info={"job_id": job.job_id},
                )
            )
            skip_stages.add(stage)
            continue
        if result.status == "unsupported":
            recorder.write(
                _make_record(
                    stage=stage,
                    shape=job.shape,
                    repeat=0,
                    phase="gate",
                    status="unsupported",
                    key_hex=key_hex,
                    detail=result.detail,
                    info={"job_id": job.job_id},
                )
            )
            skip_stages.add(stage)
            continue
        if result.status != "ok":
            status = (
                result.status
                if result.status in {"error", "blocked", "unsupported"}
                else "error"
            )
            recorder.write(
                _make_record(
                    stage=stage,
                    shape=job.shape,
                    repeat=0,
                    phase="gate",
                    status=status,
                    key_hex=key_hex,
                    detail=result.detail,
                    info={"job_id": job.job_id},
                )
            )
            skip_stages.add(stage)
            continue
        if not _outputs_equal(result.artifact.output, expected):
            recorder.write(
                _make_record(
                    stage=stage,
                    shape=job.shape,
                    repeat=0,
                    phase="gate",
                    status="error",
                    key_hex=key_hex,
                    detail=f"{stage} correctness mismatch against reference output",
                    info={"job_id": job.job_id},
                )
            )
            return False, skip_stages
    return True, skip_stages


def _run_miss_shape(
    recorder: _Recorder,
    backend: Any,
    shape: Shape,
    *,
    config: dict[str, Any],
    fixed_key: bytes,
    fixed_key_hex: str,
) -> None:
    if _shape_complete(recorder, shape, config):
        recorder.log(f"skip completed shape {shape.op} m={shape.m} k={shape.k} n={shape.n}")
        return
    warmup, measured, _total = _repeats_for(config)
    job = backend.new_job(shape, key=fixed_key, target=HARDEST_TARGET)
    try:
        try:
            backend.prepare(job)
        except Exception as exc:
            recorder.write(
                _make_record(
                    stage="prepare",
                    shape=shape,
                    repeat=0,
                    phase="setup",
                    status="error",
                    key_hex=fixed_key_hex,
                    detail=f"prepare: {type(exc).__name__}: {exc}",
                    info={"job_id": job.job_id},
                )
            )
            return
        persistent_memory = memory_snapshot()
        gate_ok, skip_stages = _run_correctness_gate(
            recorder, backend, job, key_hex=fixed_key_hex
        )
        if not gate_ok:
            return

        setup_stage, setup_method, setup_cuda = SETUP_STAGE
        if (setup_stage, shape, 0) not in recorder.keys:
            status, _host, _gpu = _run_stage_once(
                recorder,
                backend,
                job,
                stage=setup_stage,
                method=setup_method,
                use_cuda=setup_cuda,
                phase="setup",
                repeat=0,
                config=config,
                key_hex=fixed_key_hex,
                persistent_memory=persistent_memory,
            )
            if status == "stopped":
                skip_stages.add(setup_stage)

        for stage, method, use_cuda in TIMED_STAGES:
            if stage in skip_stages or (stage, shape) in recorder.unsupported:
                continue
            if _stage_complete(
                recorder, stage, shape, config, require_setup=False
            ):
                continue
            stopped = False
            for phase, start in (("warmup", 0), ("timed", warmup)):
                count = warmup if phase == "warmup" else measured
                for offset in range(count):
                    if stopped:
                        break
                    repeat = start + offset
                    if (stage, shape, repeat) in recorder.keys:
                        continue
                    status, _host, _gpu = _run_stage_once(
                        recorder,
                        backend,
                        job,
                        stage=stage,
                        method=method,
                        use_cuda=use_cuda,
                        phase=phase,
                        repeat=repeat,
                        config=config,
                        key_hex=fixed_key_hex,
                        persistent_memory=persistent_memory,
                    )
                    if status == "stopped":
                        stopped = True
                        break
    finally:
        release = getattr(backend, "release", None)
        if callable(release):
            try:
                release(job)
            except Exception as exc:
                recorder.log(f"release failed for {shape}: {exc}")


def _run_calibration_shape(
    recorder: _Recorder,
    backend: Any,
    shape: Shape,
    *,
    config: dict[str, Any],
    fixed_key: bytes,
    fixed_key_hex: str,
) -> None:
    stage, method, use_cuda = CALIBRATION_STAGE
    if _stage_complete(recorder, stage, shape, config, require_setup=False):
        return
    warmup, measured, _total = _repeats_for(config)
    job = backend.new_job(shape, key=fixed_key, target=HARDEST_TARGET)
    try:
        try:
            backend.prepare(job)
        except Exception as exc:
            recorder.write(
                _make_record(
                    stage="prepare",
                    shape=shape,
                    repeat=0,
                    phase="setup",
                    status="error",
                    key_hex=fixed_key_hex,
                    detail=f"calibration prepare: {type(exc).__name__}: {exc}",
                    info={"job_id": job.job_id},
                )
            )
            return
        persistent_memory = memory_snapshot()
        gate_ok, skip_stages = _run_correctness_gate(
            recorder,
            backend,
            job,
            key_hex=fixed_key_hex,
            gate_stages=((stage, method),),
        )
        if not gate_ok or stage in skip_stages:
            return
        stopped = (stage, shape) in recorder.unsupported
        for phase, start in (("warmup", 0), ("timed", warmup)):
            count = warmup if phase == "warmup" else measured
            for offset in range(count):
                if stopped:
                    break
                repeat = start + offset
                if (stage, shape, repeat) in recorder.keys:
                    continue
                status, _host, _gpu = _run_stage_once(
                    recorder,
                    backend,
                    job,
                    stage=stage,
                    method=method,
                    use_cuda=use_cuda,
                    phase=phase,
                    repeat=repeat,
                    config=config,
                    key_hex=fixed_key_hex,
                    persistent_memory=persistent_memory,
                )
                if status == "stopped":
                    stopped = True
                    break
    finally:
        release = getattr(backend, "release", None)
        if callable(release):
            try:
                release(job)
            except Exception as exc:
                recorder.log(f"calibration release failed: {exc}")


def _run_fixture_fallback(
    recorder: _Recorder,
    fixture_verifier: Callable[[], tuple[Verdict, int, float]] | None,
) -> None:
    key = ("L3_fixture_verify", FIXTURE_SHAPE, 0)
    if key in recorder.keys:
        return
    if fixture_verifier is None:
        from .fixture_proof import verify_fixture

        fixture_verifier = verify_fixture
    started = time.perf_counter()
    try:
        verdict, proof_bytes, verify_ms = fixture_verifier()
        host_ms = (time.perf_counter() - started) * 1000.0
    except Exception as exc:
        recorder.write(
            _make_record(
                stage="L3_fixture_verify",
                shape=FIXTURE_SHAPE,
                repeat=0,
                phase="l3",
                status="error",
                key_hex=None,
                detail=f"fixture verification failed: {type(exc).__name__}: {exc}",
                info={"fixture": True},
            )
        )
        return
    status = "ok" if verdict.accepted else "rejected"
    info = {
        "fixture": True,
        "proof_bytes": int(proof_bytes),
        "cert_version": 2,
        "cert_version_name": "CERT_VERSION_ZK_V2_MOE",
        "proof_mode": "fixture_v2_stark_proof",
        "fixture_m": FIXTURE_SHAPE.m,
        "fixture_n": FIXTURE_SHAPE.n,
        "fixture_k": FIXTURE_SHAPE.k,
        "worker_verify_ms": float(verify_ms),
        "accepted": bool(verdict.accepted),
        "reason": verdict.reason,
    }
    recorder.write(
        _make_record(
            stage="L3_fixture_verify",
            shape=FIXTURE_SHAPE,
            repeat=0,
            phase="l3",
            status=status,
            key_hex=None,
            host_ms=host_ms,
            detail=verdict.reason,
            info=info,
        )
    )


def _run_l3_shape(
    recorder: _Recorder,
    backend: Any,
    verify: Callable[[Any], Any],
    shape: Shape,
    *,
    config: dict[str, Any],
    fixed_key: bytes,
    fixed_key_hex: str,
) -> None:
    l3_repeats = config.get("l3_repeats")
    if isinstance(l3_repeats, bool) or not isinstance(l3_repeats, int) or l3_repeats < 0:
        raise ValueError("l3_repeats must be a non-negative integer")
    for repeat in range(l3_repeats):
        if ("L3_prove", shape, repeat) in recorder.keys:
            continue
        job = backend.new_job(shape, key=fixed_key, target=EASIEST_TARGET)
        try:
            try:
                backend.prepare(job)
            except Exception as exc:
                recorder.write(
                    _make_record(
                        stage="L3_prove",
                        shape=shape,
                        repeat=repeat,
                        phase="l3",
                        status="error",
                        key_hex=fixed_key_hex,
                        detail=f"L3 prepare: {type(exc).__name__}: {exc}",
                        info={"job_id": job.job_id},
                    )
                )
                continue

            try:
                expected = backend.reference_output(job)
                l0_result = backend.run_l0_int8(job)
                l2_result = backend.run_l2(job)
            except Exception as exc:
                recorder.write(
                    _make_record(
                        stage="L3_prove",
                        shape=shape,
                        repeat=repeat,
                        phase="l3",
                        status="error",
                        key_hex=fixed_key_hex,
                        detail=f"L3 correctness gate: {type(exc).__name__}: {exc}",
                        info={"job_id": job.job_id},
                    )
                )
                continue

            if l0_result.status == "unsupported" or l2_result.status == "unsupported":
                detail = "; ".join(
                    part
                    for part in (l0_result.detail, l2_result.detail)
                    if part
                )
                recorder.write(
                    _make_record(
                        stage="L3_prove",
                        shape=shape,
                        repeat=repeat,
                        phase="l3",
                        status="blocked",
                        key_hex=fixed_key_hex,
                        detail=f"L3 gate unsupported: {detail}",
                        info={"job_id": job.job_id},
                    )
                )
                continue
            if l0_result.status != "ok" or l2_result.status != "ok":
                detail = "; ".join(
                    part
                    for part in (l0_result.detail, l2_result.detail)
                    if part
                )
                recorder.write(
                    _make_record(
                        stage="L3_prove",
                        shape=shape,
                        repeat=repeat,
                        phase="l3",
                        status="error",
                        key_hex=fixed_key_hex,
                        detail=f"L3 correctness gate failed: {detail}",
                        info={"job_id": job.job_id},
                    )
                )
                continue
            if not _outputs_equal(
                l0_result.artifact.output, expected
            ) or not _outputs_equal(l2_result.artifact.output, expected):
                recorder.write(
                    _make_record(
                        stage="L3_prove",
                        shape=shape,
                        repeat=repeat,
                        phase="l3",
                        status="error",
                        key_hex=fixed_key_hex,
                        detail="L3 correctness gate: output mismatch against reference",
                        info={"job_id": job.job_id},
                    )
                )
                continue

            try:
                prove_timed = timed(
                    lambda: backend.run_l3_prove(job, l2_result),
                    cuda=False,
                )
                l3_result = prove_timed.value
            except Exception as exc:
                recorder.write(
                    _make_record(
                        stage="L3_prove",
                        shape=shape,
                        repeat=repeat,
                        phase="l3",
                        status="error",
                        key_hex=fixed_key_hex,
                        detail=f"L3 prove: {type(exc).__name__}: {exc}",
                        info={"job_id": job.job_id},
                    )
                )
                continue

            if l3_result.status == "ok" and l3_result.artifact is not None:
                artifact = l3_result.artifact
                prove_info: dict[str, Any] = {
                    "job_id": job.job_id,
                    "proof_bytes": int(artifact.proof_bytes),
                    "cert_version": int(artifact.cert_version),
                    "cert_version_name": artifact.cert_version_name,
                    "proof_mode": artifact.proof_mode,
                }
                if l3_result.substage_ms:
                    prove_info["substage_ms"] = dict(l3_result.substage_ms)
                recorder.write(
                    _make_record(
                        stage="L3_prove",
                        shape=shape,
                        repeat=repeat,
                        phase="l3",
                        status="ok",
                        key_hex=fixed_key_hex,
                        host_ms=float(prove_timed.host_ms),
                        detail=l3_result.detail,
                        info=prove_info,
                    )
                )
                try:
                    request = backend.verification_request(job, l3_result)
                    verify_timed = timed(lambda: verify(request), cuda=False)
                    response = verify_timed.value
                except Exception as exc:
                    recorder.write(
                        _make_record(
                            stage="L3_verify",
                            shape=shape,
                            repeat=repeat,
                            phase="l3",
                            status="error",
                            key_hex=fixed_key_hex,
                            detail=f"L3 verify: {type(exc).__name__}: {exc}",
                            info={
                                "job_id": job.job_id,
                                "proof_bytes": int(artifact.proof_bytes),
                            },
                        )
                    )
                    continue
                accepted = bool(response.verdict.accepted)
                verify_info = {
                    "job_id": job.job_id,
                    "accepted": accepted,
                    "reason": response.verdict.reason,
                    "worker_verify_ms": response.worker_verify_ms,
                    "maxrss_bytes": response.maxrss_bytes,
                    "proof_bytes": int(artifact.proof_bytes),
                    "proof_mode": artifact.proof_mode,
                    "cert_version": int(artifact.cert_version),
                    "cert_version_name": artifact.cert_version_name,
                }
                recorder.write(
                    _make_record(
                        stage="L3_verify",
                        shape=shape,
                        repeat=repeat,
                        phase="l3",
                        status="ok" if accepted else "rejected",
                        key_hex=fixed_key_hex,
                        host_ms=float(verify_timed.host_ms),
                        detail=response.verdict.reason,
                        info=verify_info,
                    )
                )
            elif l3_result.status == "blocked":
                recorder.write(
                    _make_record(
                        stage="L3_prove",
                        shape=shape,
                        repeat=repeat,
                        phase="l3",
                        status="blocked",
                        key_hex=fixed_key_hex,
                        host_ms=float(prove_timed.host_ms),
                        detail=l3_result.detail,
                        info={"job_id": job.job_id},
                    )
                )
            else:
                status = (
                    l3_result.status
                    if l3_result.status in {"error", "unsupported"}
                    else "error"
                )
                recorder.write(
                    _make_record(
                        stage="L3_prove",
                        shape=shape,
                        repeat=repeat,
                        phase="l3",
                        status=status,
                        key_hex=fixed_key_hex,
                        host_ms=float(prove_timed.host_ms),
                        detail=l3_result.detail,
                        info={"job_id": job.job_id},
                    )
                )
        finally:
            release = getattr(backend, "release", None)
            if callable(release):
                try:
                    release(job)
                except Exception as exc:
                    recorder.log(f"L3 release failed for {shape}: {exc}")


def run_experiment(
    config_path: Path,
    out_dir: Path,
    *,
    resume: bool = True,
    backend: Any | None = None,
    verify: Callable[[Any], Any] | None = None,
    shapes_path: Path | None = None,
    fixture_verifier: Callable[[], tuple[Verdict, int, float]] | None = None,
    gpu_identity_fn: Callable[[], dict[str, Any]] | None = None,
) -> None:
    """Run the configured benchmark and write metadata, samples, and run log."""
    config_path = Path(config_path)
    out_dir = Path(out_dir)
    if shapes_path is None:
        shapes_path = DEFAULT_SHAPES_PATH
    shapes_path = Path(shapes_path)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("experiment config must be a JSON object")
    for field_name in (
        "fixed_key_hex",
        "warmup_repeats",
        "measured_repeats",
        "l3_m_values",
        "l3_repeats",
        "calibration_shapes",
        "hit_rates",
    ):
        if field_name not in config:
            raise ValueError(f"experiment config missing field: {field_name}")
    fixed_key_hex = config["fixed_key_hex"]
    if not isinstance(fixed_key_hex, str) or len(fixed_key_hex) != 64:
        raise ValueError("fixed_key_hex must be 64 hex characters")
    try:
        fixed_key = bytes.fromhex(fixed_key_hex)
    except ValueError as exc:
        raise ValueError(f"fixed_key_hex is not valid hex: {exc}") from exc
    if len(fixed_key) != 32:
        raise ValueError("fixed_key_hex must encode 32 bytes")

    shapes_config = load_shapes(shapes_path)
    _repeats_for(config)

    if backend is None:
        from .pearl_backend import PearlBackend

        backend = PearlBackend()
    if verify is None:
        from .verifier_process import run_verifier

        verify = run_verifier

    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / "samples.jsonl"
    log_path = out_dir / "run.log"
    metadata_path = out_dir / "metadata.json"

    metadata: dict[str, Any] | None = None
    if resume:
        _truncate_unterminated(samples_path)
        existing_records = load_samples(samples_path)
        if metadata_path.exists() and metadata_path.stat().st_size > 0:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        existing_records = []

    if metadata is None:
        metadata = collect_metadata(
            out_dir,
            config_path,
            shapes_path,
            config=config,
            shapes_config=shapes_config,
            gpu_identity_fn=gpu_identity_fn,
        )
        metadata_path.write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    recorder = _Recorder(
        samples_path, log_path, existing_records, resume=resume
    )
    try:
        recorder.log(f"run start out_dir={out_dir}")
        for shape in iter_shapes(shapes_config):
            _run_miss_shape(
                recorder,
                backend,
                shape,
                config=config,
                fixed_key=fixed_key,
                fixed_key_hex=fixed_key_hex,
            )

        for dims in config["calibration_shapes"]:
            if (
                not isinstance(dims, (list, tuple))
                or len(dims) != 3
                or any(
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or value <= 0
                    for value in dims
                )
            ):
                raise ValueError(
                    f"calibration shape must be three positive integers: {dims!r}"
                )
            calibration_shape = Shape(
                op="calibration", m=int(dims[0]), k=int(dims[1]), n=int(dims[2])
            )
            _run_calibration_shape(
                recorder,
                backend,
                calibration_shape,
                config=config,
                fixed_key=fixed_key,
                fixed_key_hex=fixed_key_hex,
            )

        l3_m_values = config["l3_m_values"]
        if not isinstance(l3_m_values, list):
            raise ValueError("l3_m_values must be a list of positive integers")
        for l3_m in l3_m_values:
            if (
                isinstance(l3_m, bool)
                or not isinstance(l3_m, int)
                or l3_m <= 0
            ):
                raise ValueError("l3_m_values must contain positive integers")
        for op in shapes_config["ops"]:
            for l3_m in l3_m_values:
                l3_shape = Shape(
                    op=op["op"], m=int(l3_m), k=int(op["k"]), n=int(op["n"])
                )
                _run_l3_shape(
                    recorder,
                    backend,
                    verify,
                    l3_shape,
                    config=config,
                    fixed_key=fixed_key,
                    fixed_key_hex=fixed_key_hex,
                )

        blocked_present = any(
            record.stage == "L3_prove" and record.status == "blocked"
            for record in recorder.records
        )
        if blocked_present:
            _run_fixture_fallback(recorder, fixture_verifier)

        recorder.log("run complete")
    finally:
        recorder.close()


__all__ = [
    "DEFAULT_SHAPES_PATH",
    "FIXTURE_SHAPE",
    "PROOF_MODE",
    "SampleRecord",
    "collect_metadata",
    "load_samples",
    "run_experiment",
]
