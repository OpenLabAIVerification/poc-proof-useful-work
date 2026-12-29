"""Host/GPU timing, memory snapshots, and GPU identity helpers."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import torch

T = TypeVar("T")


@dataclass(frozen=True)
class TimedResult:
    value: T
    host_ms: float
    gpu_ms: float | None


def timed(fn: Callable[[], T], *, cuda: bool) -> TimedResult:
    """Run ``fn`` once and return its value plus host (and optionally GPU) ms.

    With ``cuda=True`` the timer synchronizes before recording the start event
    and after recording the end event. Host time spans the whole bracketed call,
    including both synchronizations.
    """
    if not cuda:
        host_start = time.perf_counter_ns()
        value = fn()
        host_end = time.perf_counter_ns()
        return TimedResult(
            value=value,
            host_ms=(host_end - host_start) / 1_000_000.0,
            gpu_ms=None,
        )

    if not torch.cuda.is_available():
        raise RuntimeError("cuda=True timing requires a CUDA device")
    host_start = time.perf_counter_ns()
    torch.cuda.synchronize()
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    value = fn()
    end_event.record()
    torch.cuda.synchronize()
    host_end = time.perf_counter_ns()
    return TimedResult(
        value=value,
        host_ms=(host_end - host_start) / 1_000_000.0,
        gpu_ms=float(start_event.elapsed_time(end_event)),
    )


def memory_snapshot() -> dict[str, int]:
    """Return live/reserved/peak CUDA allocator byte counters (zeros on CPU)."""
    if not torch.cuda.is_available():
        return {
            "allocated": 0,
            "reserved": 0,
            "max_allocated": 0,
            "max_reserved": 0,
        }
    return {
        "allocated": int(torch.cuda.memory_allocated()),
        "reserved": int(torch.cuda.memory_reserved()),
        "max_allocated": int(torch.cuda.max_memory_allocated()),
        "max_reserved": int(torch.cuda.max_memory_reserved()),
    }


def _run(command: list[str]) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        return False, detail or f"exit status {completed.returncode}"
    return True, completed.stdout.strip()


def _number(text: str) -> float | int | str | None:
    cleaned = text.strip()
    if not cleaned or cleaned.upper() in {"[N/A]", "N/A", "NOT SUPPORTED"}:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return cleaned
    if value.is_integer():
        return int(value)
    return value


def _parse_gpu_row(row: str) -> dict[str, Any]:
    parts = [part.strip() for part in row.split(",")]
    names = [
        "name",
        "uuid",
        "driver_version",
        "memory_total_mib",
        "max_sm_clock_mhz",
        "power_limit_w",
    ]
    result: dict[str, Any] = {}
    for index, name in enumerate(names):
        raw = parts[index] if index < len(parts) else ""
        if name in {"name", "uuid", "driver_version"}:
            result[name] = raw or None
        else:
            result[name] = _number(raw)
    return result


def _parse_compute_processes(output: str) -> list[dict[str, Any]]:
    processes: list[dict[str, Any]] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        pid_text = parts[0] if parts else ""
        try:
            pid: int | None = int(pid_text)
        except ValueError:
            pid = None
        processes.append(
            {
                "pid": pid,
                "process_name": parts[1] if len(parts) > 1 else None,
                "used_memory_mib": _number(parts[2]) if len(parts) > 2 else None,
            }
        )
    return processes


def gpu_identity() -> dict[str, Any]:
    """Collect nvidia-smi identity fields and current compute processes."""
    identity: dict[str, Any] = {
        "name": None,
        "uuid": None,
        "driver_version": None,
        "memory_total_mib": None,
        "max_sm_clock_mhz": None,
        "power_limit_w": None,
        "compute_processes": [],
        "available": False,
        "error": None,
    }
    ok, output = _run(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid,driver_version,memory.total,clocks.max.sm,power.limit",
            "--format=csv,noheader,nounits",
        ]
    )
    if ok and output:
        first_row = next((line for line in output.splitlines() if line.strip()), "")
        identity.update(_parse_gpu_row(first_row))
        identity["available"] = True
    else:
        identity["error"] = output

    ok, process_output = _run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    if ok:
        identity["compute_processes"] = _parse_compute_processes(process_output)
    else:
        identity["compute_processes_error"] = process_output
    return identity


__all__ = [
    "TimedResult",
    "gpu_identity",
    "memory_snapshot",
    "timed",
]
