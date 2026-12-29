"""Summaries, extrapolation, and mechanical validity checks for a run directory.

The report writer consumes only ``metadata.json`` and ``samples.jsonl`` from a
run directory.  Statistics for the cost ladder use timed, successful samples
only; setup records, forced-hit L3 proof work, and labelled fixture checks are
kept in separate sections rather than folded into per-job steady-state costs.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .config import iter_shapes, load_shapes
from .records import Shape
from .runner import DEFAULT_SHAPES_PATH, load_samples

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_HIT_RATES = (1e-9, 1e-6, 1e-4)
L3_STAGES = ("L3_prove", "L3_verify", "L3_fixture_verify")
GEMM_STAGES = {"L0_int8", "L0_bf16", "L2"}
INT8_PEAK_STAGES = {"L0_int8", "L2"}
TERMINAL_STATUSES = {"ok", "unsupported", "error", "blocked", "rejected"}

REQUIRED_METADATA_FIELDS = (
    "schema_version",
    "run_id",
    "started_utc",
    "git_commit",
    "pearl_commit",
    "uv_lock_sha256",
    "config_sha256",
    "shapes_sha256",
    "toolchain_sha256",
    "gpu",
    "versions",
    "proof_mode",
)
HASH_FIELDS = (
    "uv_lock_sha256",
    "config_sha256",
    "shapes_sha256",
    "toolchain_sha256",
)
REQUIRED_GPU_FIELDS = (
    "name",
    "uuid",
    "driver_version",
    "memory_total_mib",
    "max_sm_clock_mhz",
    "power_limit_w",
)
REQUIRED_VERSION_FIELDS = ("python", "torch", "cuda", "rustc")

_FAILED_VERIFIER_MARKERS = (
    "exited with status",
    "non-zero exit",
    "nonzero exit",
    "timeout",
    "timed out",
    "invalid json",
    "invalid verifier response",
    "schema",
    "could not start verifier",
    "could not serialize",
    "failed process",
    "process failed",
    "traceback",
)


def _field(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def _finite_nonnegative(value: Any) -> float | None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        return None
    return float(value)


def _timing_ms(record: Any) -> float | None:
    """Primary wall-clock timing for a sample record, in milliseconds."""
    host = _finite_nonnegative(_field(record, "host_ms"))
    if host is not None:
        return host
    return _finite_nonnegative(_field(record, "gpu_ms"))


def _is_timed_ok(record: Any) -> bool:
    return (
        _field(record, "phase") == "timed"
        and _field(record, "status") == "ok"
    )


def median_ms(records: Iterable[Any]) -> float | None:
    """Median host/wall-clock milliseconds over timed, successful records."""
    values = [
        value
        for record in records
        if _is_timed_ok(record)
        and (value := _timing_ms(record)) is not None
    ]
    if not values:
        return None
    return float(statistics.median(values))


def _percentile(sorted_values: list[float], fraction: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires at least one value")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = (len(sorted_values) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def throughput_tops(m: int, k: int, n: int, ms: float) -> float:
    """Return effective TOPS for an m x k by k x n GEMM taking ``ms`` ms."""
    for name, value in (("m", m), ("k", k), ("n", n)):
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    duration = _finite_nonnegative(ms)
    if duration is None or duration <= 0:
        raise ValueError("ms must be a positive finite number")
    flops = 2.0 * m * k * n
    return flops / (duration * 1e-3) / 1e12


def ratio(l2_ms: float | None, l0_ms: float | None) -> float | None:
    """Return L2/L0 ratio, or None when either timing is absent or invalid."""
    numerator = _finite_nonnegative(l2_ms)
    denominator = _finite_nonnegative(l0_ms)
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def amortized_ms(
    l2_ms: float,
    l3_prove_ms: float,
    l3_verify_ms: float,
    hit_rate: float,
) -> float:
    """Expected per-GEMM milliseconds including a hypothetical hit rate."""
    values = []
    for name, value in (
        ("l2_ms", l2_ms),
        ("l3_prove_ms", l3_prove_ms),
        ("l3_verify_ms", l3_verify_ms),
    ):
        checked = _finite_nonnegative(value)
        if checked is None:
            raise ValueError(f"{name} must be a non-negative finite number")
        values.append(checked)
    rate = _finite_nonnegative(hit_rate)
    if rate is None or rate > 1.0:
        raise ValueError("hit_rate must be a finite number between 0 and 1")
    return values[0] + rate * (values[1] + values[2])


def per_token_ms(
    op_ms: Mapping[str, float],
    *,
    lm_head_ms: float | None = None,
    layers: int = 64,
    tokens: int = 1,
    per_layer: Mapping[str, int] | None = None,
    lm_head_per_token: int = 1,
) -> dict[str, float]:
    """Extrapolate per-token cost from measured GEMM timings.

    ``op_ms`` maps per-layer operation names to measured milliseconds for a
    batch of ``tokens`` tokens.  Each operation contributes
    ``per_layer.get(op, 1)`` GEMMs per layer; the LM-head timing is separate.
    The result is an extrapolation from GEMM timings, not a serving result.
    """
    if isinstance(layers, bool) or not isinstance(layers, int) or layers <= 0:
        raise ValueError("layers must be a positive integer")
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
        raise ValueError("tokens must be a positive integer")
    if (
        isinstance(lm_head_per_token, bool)
        or not isinstance(lm_head_per_token, int)
        or lm_head_per_token < 0
    ):
        raise ValueError("lm_head_per_token must be a non-negative integer")
    counts = dict(per_layer or {})
    lm_head_value = lm_head_ms
    if lm_head_value is None and "lm_head" in op_ms:
        lm_head_value = op_ms["lm_head"]

    per_layer_total = 0.0
    for op, value in op_ms.items():
        if op == "lm_head" and lm_head_ms is not None:
            continue
        count = counts.get(op, 0 if op == "lm_head" else 1)
        if count == 0:
            continue
        checked = _finite_nonnegative(value)
        if checked is None:
            raise ValueError(f"timing for {op} must be a non-negative finite number")
        per_layer_total += checked * count

    lm_total = 0.0
    if lm_head_value is not None:
        checked_lm = _finite_nonnegative(lm_head_value)
        if checked_lm is None:
            raise ValueError("lm_head_ms must be a non-negative finite number")
        lm_total = checked_lm * lm_head_per_token

    all_layers = per_layer_total * layers
    return {
        "per_layer_ms": per_layer_total / tokens,
        "all_layers_ms": all_layers / tokens,
        "lm_head_ms": lm_total / tokens,
        "total_ms": (all_layers + lm_total) / tokens,
    }


def _fmt(value: float | int | bool | str | None, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.{digits}f}"
    return str(value)


def _md_num(value: float | int | None, digits: int = 3, suffix: str = "") -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return f"{value}{suffix}"
    if not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}{suffix}"


def _rate_label(rate: float) -> str:
    return f"{rate:.0e}"


def _load_run(run_dir: Path) -> tuple[dict[str, Any], list[Any], list[str]]:
    run_dir = Path(run_dir)
    issues: list[str] = []
    metadata: dict[str, Any] = {}
    metadata_path = run_dir / "metadata.json"
    if not metadata_path.exists():
        issues.append("missing metadata.json")
    else:
        try:
            loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                metadata = loaded
            else:
                issues.append("metadata.json must be a JSON object")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            issues.append(f"invalid metadata.json: {exc}")

    records: list[Any] = []
    samples_path = run_dir / "samples.jsonl"
    if not samples_path.exists():
        issues.append("missing samples.jsonl")
    else:
        try:
            records = load_samples(samples_path)
        except (OSError, ValueError) as exc:
            issues.append(f"invalid samples.jsonl: {exc}")
    return metadata, records, issues


def _experiment_config(metadata: Mapping[str, Any]) -> dict[str, Any]:
    config = metadata.get("experiment_config")
    return dict(config) if isinstance(config, dict) else {}


def _hit_rates(metadata: Mapping[str, Any]) -> list[float]:
    config = _experiment_config(metadata)
    raw = config.get("hit_rates", list(DEFAULT_HIT_RATES))
    if not isinstance(raw, (list, tuple)):
        return list(DEFAULT_HIT_RATES)
    rates: list[float] = []
    for value in raw:
        checked = _finite_nonnegative(value)
        if checked is not None and checked <= 1.0:
            rates.append(checked)
    return rates or list(DEFAULT_HIT_RATES)


def _shapes_config(metadata: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = metadata.get("shapes_config")
    if isinstance(raw, dict):
        try:
            return load_shapes_dict(raw)
        except ValueError:
            return None
    shapes_path = metadata.get("shapes_path")
    if isinstance(shapes_path, str) and shapes_path:
        path = Path(shapes_path)
        if path.exists():
            try:
                return load_shapes(path)
            except ValueError:
                return None
    if DEFAULT_SHAPES_PATH.exists():
        try:
            return load_shapes(DEFAULT_SHAPES_PATH)
        except ValueError:
            return None
    return None


def load_shapes_dict(cfg: Any) -> dict[str, Any]:
    """Validate an already-parsed shape config mapping."""
    if not isinstance(cfg, dict):
        raise ValueError("shape config must be a JSON object")
    for key in ("m_values", "ops", "layers", "lm_head_per_token", "provenance"):
        if key not in cfg:
            raise ValueError(f"shape config missing field: {key}")
    return cfg


def _group_records(records: list[Any]) -> dict[tuple[str, Shape], list[Any]]:
    groups: dict[tuple[str, Shape], list[Any]] = defaultdict(list)
    for record in records:
        stage = _field(record, "stage")
        shape = _field(record, "shape")
        if isinstance(stage, str) and isinstance(shape, Shape):
            groups[(stage, shape)].append(record)
    return groups


def _peak_calibration(records: list[Any]) -> tuple[float | None, list[dict[str, Any]]]:
    groups: dict[Shape, list[Any]] = defaultdict(list)
    for record in records:
        if (
            _field(record, "stage") == "L0_int8"
            and _field(record, "shape").op == "calibration"
        ):
            groups[_field(record, "shape")].append(record)
    calibration_rows: list[dict[str, Any]] = []
    peak: float | None = None
    for shape in sorted(groups, key=lambda s: (s.m, s.k, s.n)):
        values = [
            value
            for record in groups[shape]
            if _is_timed_ok(record) and (value := _timing_ms(record)) is not None
        ]
        if not values:
            continue
        med = float(statistics.median(values))
        tops = throughput_tops(shape.m, shape.k, shape.n, med) if med > 0 else None
        calibration_rows.append(
            {
                "shape": shape,
                "count": len(values),
                "median_ms": med,
                "tops": tops,
            }
        )
        if tops is not None and (peak is None or tops > peak):
            peak = tops
    return peak, calibration_rows


def _l3_stats(records: list[Any]) -> dict[str, dict[str, Any]]:
    by_op: dict[str, dict[str, Any]] = {}
    ops = sorted(
        {
            _field(record, "shape").op
            for record in records
            if _field(record, "stage") in L3_STAGES
            and isinstance(_field(record, "shape"), Shape)
        }
    )
    for op in ops:
        prove_ok = [
            record
            for record in records
            if _field(record, "stage") == "L3_prove"
            and _field(record, "shape").op == op
            and _field(record, "phase") == "l3"
            and _field(record, "status") == "ok"
        ]
        prove_values = [
            value
            for record in prove_ok
            if (value := _finite_nonnegative(_field(record, "host_ms"))) is not None
        ]
        blocked = [
            record
            for record in records
            if _field(record, "stage") == "L3_prove"
            and _field(record, "shape").op == op
            and _field(record, "status") == "blocked"
        ]
        verify_ok = [
            record
            for record in records
            if _field(record, "stage") == "L3_verify"
            and _field(record, "shape").op == op
            and _field(record, "phase") == "l3"
            and _field(record, "status") == "ok"
            and isinstance(_field(record, "info"), dict)
            and _field(record, "info").get("accepted") is True
        ]
        worker_values = []
        host_values = []
        rss_values = []
        proof_bytes: list[int] = []
        cert_versions: list[str] = []
        proof_modes: list[str] = []
        for record in prove_ok:
            info = _field(record, "info") or {}
            if isinstance(info.get("proof_bytes"), int):
                proof_bytes.append(info["proof_bytes"])
            if info.get("cert_version_name"):
                cert_versions.append(str(info["cert_version_name"]))
            if info.get("proof_mode"):
                proof_modes.append(str(info["proof_mode"]))
        for record in verify_ok:
            info = _field(record, "info") or {}
            worker = _finite_nonnegative(info.get("worker_verify_ms"))
            if worker is not None:
                worker_values.append(worker)
            host = _finite_nonnegative(_field(record, "host_ms"))
            if host is not None:
                host_values.append(host)
            rss = _finite_nonnegative(info.get("maxrss_bytes"))
            if rss is not None:
                rss_values.append(rss)
            if isinstance(info.get("proof_bytes"), int):
                proof_bytes.append(info["proof_bytes"])
        prove_ms = float(statistics.median(prove_values)) if prove_values else None
        worker_ms = (
            float(statistics.median(worker_values)) if worker_values else None
        )
        host_ms = float(statistics.median(host_values)) if host_values else None
        # For amortization prefer the worker's verifier timing, then parent host.
        verify_ms = worker_ms if worker_ms is not None else host_ms
        by_op[op] = {
            "prove_ms": prove_ms,
            "worker_verify_ms": worker_ms,
            "verify_host_ms": host_ms,
            "verify_ms": verify_ms,
            "proof_bytes": max(proof_bytes) if proof_bytes else None,
            "cert_version_name": cert_versions[-1] if cert_versions else None,
            "proof_mode": proof_modes[-1] if proof_modes else None,
            "maxrss_bytes": max(rss_values) if rss_values else None,
            "blocked": bool(blocked),
            "blocked_detail": _field(blocked[-1], "detail") if blocked else "",
            "accepted": bool(verify_ok),
        }
    return by_op


def _summary_rows(
    records: list[Any], metadata: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], float | None, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    groups = _group_records(records)
    peak, calibration_rows = _peak_calibration(records)
    l3 = _l3_stats(records)
    rates = _hit_rates(metadata)
    amortized_columns = [f"amortized_{_rate_label(rate)}_ms" for rate in rates]

    base_rows: list[dict[str, Any]] = []
    l0_medians: dict[Shape, float] = {}
    for (stage, shape), group in groups.items():
        timed_ok = [record for record in group if _is_timed_ok(record)]
        values = [
            value
            for record in timed_ok
            if (value := _timing_ms(record)) is not None
        ]
        if not values:
            continue
        sorted_values = sorted(values)
        med = float(statistics.median(values))
        if stage == "L0_int8":
            l0_medians[shape] = med
        gpu_values = [
            value
            for record in timed_ok
            if (value := _finite_nonnegative(_field(record, "gpu_ms"))) is not None
        ]
        tops: float | None = None
        if stage in GEMM_STAGES and med > 0:
            tops = throughput_tops(shape.m, shape.k, shape.n, med)
        peak_percent: float | None = None
        if (
            stage in INT8_PEAK_STAGES
            and peak is not None
            and peak > 0
            and tops is not None
        ):
            peak_percent = 100.0 * tops / peak

        persistent = None
        for record in group:
            info = _field(record, "info") or {}
            if isinstance(info, dict) and isinstance(info.get("persistent_memory"), dict):
                persistent = info["persistent_memory"]
                break
        persistent_allocated = None
        persistent_reserved = None
        if isinstance(persistent, dict):
            persistent_allocated = _finite_nonnegative(persistent.get("allocated"))
            persistent_reserved = _finite_nonnegative(persistent.get("reserved"))
        max_allocated = None
        max_reserved = None
        for record in group:
            memory = _field(record, "memory")
            if not isinstance(memory, dict):
                continue
            allocated = _finite_nonnegative(memory.get("max_allocated"))
            reserved = _finite_nonnegative(memory.get("max_reserved"))
            if allocated is not None and (max_allocated is None or allocated > max_allocated):
                max_allocated = allocated
            if reserved is not None and (max_reserved is None or reserved > max_reserved):
                max_reserved = reserved
        transient_allocated = None
        if max_allocated is not None:
            base = persistent_allocated or 0.0
            transient_allocated = max(0.0, max_allocated - base)
        transient_reserved = None
        if max_reserved is not None:
            base = persistent_reserved or 0.0
            transient_reserved = max(0.0, max_reserved - base)

        row: dict[str, Any] = {
            "op": shape.op,
            "m": shape.m,
            "k": shape.k,
            "n": shape.n,
            "stage": stage,
            "status": "ok",
            "count": len(values),
            "median_ms": med,
            "p10_ms": _percentile(sorted_values, 0.10),
            "p90_ms": _percentile(sorted_values, 0.90),
            "min_ms": sorted_values[0],
            "max_ms": sorted_values[-1],
            "gpu_median_ms": (
                float(statistics.median(gpu_values)) if gpu_values else None
            ),
            "throughput_tops": tops,
            "peak_percent": peak_percent,
            "ratio_to_l0": None,
            "context_only": stage == "L0_bf16",
            "persistent_allocated_bytes": (
                int(persistent_allocated) if persistent_allocated is not None else None
            ),
            "persistent_reserved_bytes": (
                int(persistent_reserved) if persistent_reserved is not None else None
            ),
            "transient_max_allocated_bytes": (
                int(transient_allocated) if transient_allocated is not None else None
            ),
            "transient_max_reserved_bytes": (
                int(transient_reserved) if transient_reserved is not None else None
            ),
        }
        for column in amortized_columns:
            row[column] = None
        base_rows.append(row)

    for row in base_rows:
        if row["stage"] == "L2":
            shape = Shape(row["op"], row["m"], row["k"], row["n"])
            l0_median = l0_medians.get(shape)
            row["ratio_to_l0"] = ratio(row["median_ms"], l0_median)
            op_l3 = l3.get(row["op"])
            if (
                op_l3 is not None
                and op_l3.get("prove_ms") is not None
                and op_l3.get("verify_ms") is not None
            ):
                for rate, column in zip(rates, amortized_columns):
                    row[column] = amortized_ms(
                        row["median_ms"],
                        op_l3["prove_ms"],
                        op_l3["verify_ms"],
                        rate,
                    )

    def sort_key(row: dict[str, Any]) -> tuple[int, str, int, int, int, str]:
        stage_order = {
            "L0_int8": 0,
            "L0_bf16": 1,
            "L1_commit": 2,
            "L1_tensor_hash": 3,
            "L1_noise": 4,
            "L2": 5,
        }
        return (
            stage_order.get(row["stage"], 99),
            row["op"],
            row["m"],
            row["k"],
            row["n"],
            row["stage"],
        )

    base_rows.sort(key=sort_key)
    return base_rows, peak, calibration_rows, l3


def _summary_columns(metadata: Mapping[str, Any]) -> list[str]:
    rates = _hit_rates(metadata)
    return [
        "op",
        "m",
        "k",
        "n",
        "stage",
        "status",
        "count",
        "median_ms",
        "p10_ms",
        "p90_ms",
        "min_ms",
        "max_ms",
        "gpu_median_ms",
        "throughput_tops",
        "peak_percent",
        "ratio_to_l0",
        "context_only",
        "persistent_allocated_bytes",
        "persistent_reserved_bytes",
        "transient_max_allocated_bytes",
        "transient_max_reserved_bytes",
        *[f"amortized_{_rate_label(rate)}_ms" for rate in rates],
    ]


def _write_summary_csv(
    path: Path, rows: list[dict[str, Any]], metadata: Mapping[str, Any]
) -> None:
    columns = _summary_columns(metadata)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _fmt(row.get(column)) for column in columns})


def _stage_label(stage: str) -> str:
    if stage == "L0_bf16":
        return "L0_bf16 (context only)"
    return stage


def _write_summary_markdown(
    path: Path,
    metadata: Mapping[str, Any],
    records: list[Any],
    rows: list[dict[str, Any]],
    peak: float | None,
    calibration_rows: list[dict[str, Any]],
    l3: dict[str, dict[str, Any]],
) -> None:
    rates = _hit_rates(metadata)
    shapes_config = _shapes_config(metadata) or {}
    layers = shapes_config.get("layers", 64)
    lm_head_per_token = shapes_config.get("lm_head_per_token", 1)
    if not isinstance(layers, int) or isinstance(layers, bool) or layers <= 0:
        layers = 64
    if (
        not isinstance(lm_head_per_token, int)
        or isinstance(lm_head_per_token, bool)
        or lm_head_per_token < 0
    ):
        lm_head_per_token = 1
    ops = shapes_config.get("ops", []) if isinstance(shapes_config, dict) else []
    per_layer = {
        op.get("op"): int(op.get("per_layer", 1))
        for op in ops
        if isinstance(op, dict) and isinstance(op.get("op"), str)
    }

    gpu = metadata.get("gpu") if isinstance(metadata.get("gpu"), dict) else {}
    versions = metadata.get("versions") if isinstance(metadata.get("versions"), dict) else {}
    lines: list[str] = []
    lines.append(f"# Pearl PoUW cost summary — {metadata.get('run_id', path.parent.name)}")
    lines.append("")
    lines.append(
        "> **Correction (2026-12-29):** the `L1_tensor_hash`, `L1_noise`, `L1_commit`, "
        "and `L2` stages in this run timed Pearl's **CPU reference implementations** "
        "in `miner_base` / `pearl_mining` (`use_cuda=False`; `gpu_ms = null` in "
        "`samples.jsonl`), **not** the `pearl_gemm` CUDA kernels. Treat all "
        "L1/L2/commitment timings and derived ratios as CPU-reference cost, not Pearl "
        "CUDA-kernel cost. `L0_int8`, `L0_bf16`, and calibration are genuine GPU "
        "measurements. A CUDA-kernel rerun is pending."
    )
    lines.append("")
    lines.append(
        "Generated from `metadata.json` and `samples.jsonl`. "
        "All timings are isolated stage/proof measurements "
        "(L1/L2/commitment use Pearl's CPU reference path; see correction above), "
        "not a serving measurement or proof of inference correctness."
    )
    lines.append("")
    lines.append(
        f"- GPU: {gpu.get('name')} (UUID {gpu.get('uuid')}), driver {gpu.get('driver_version')}"
    )
    lines.append(
        f"- Pearl commit: `{metadata.get('pearl_commit')}`; proof mode: `{metadata.get('proof_mode')}`"
    )
    lines.append(
        f"- Versions: Python {versions.get('python')}, Torch {versions.get('torch')}, "
        f"CUDA {versions.get('cuda')} (toolkit {versions.get('cuda_toolkit')}), Rust {versions.get('rustc')}"
    )
    lines.append(
        f"- Measured plain-int8 calibration peak: "
        f"{_md_num(peak, 3, ' TOPS') if peak is not None else 'unavailable'}"
    )
    lines.append("")

    lines.append("## Cost ladder per shape (milliseconds; timed successful samples only)")
    lines.append("")
    lines.append(
        "Effective throughput uses the measured plain-int8 GEMM peak from this same run. "
        "`L0_bf16` is context only and has no int8 peak percentage. Blank cells mean the "
        "stage or baseline was not available, not zero."
    )
    lines.append("")
    lines.append(
        "| op | m | k | n | stage | n | median ms | p10 ms | p90 ms | min ms | max ms | "
        "effective throughput (TOPS) | % measured int8 peak | L2/L0 ratio |"
    )
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["op"]),
                    str(row["m"]),
                    str(row["k"]),
                    str(row["n"]),
                    _stage_label(row["stage"]),
                    str(row["count"]),
                    _md_num(row["median_ms"]),
                    _md_num(row["p10_ms"]),
                    _md_num(row["p90_ms"]),
                    _md_num(row["min_ms"]),
                    _md_num(row["max_ms"]),
                    _md_num(row["throughput_tops"]),
                    _md_num(row["peak_percent"], 2),
                    _md_num(row["ratio_to_l0"], 3),
                ]
            )
            + " |"
        )
    if not rows:
        lines.append("| _none_ | | | | | | | | | | | | | |")
    lines.append("")

    lines.append("## Measured plain-int8 peak calibration (same run)")
    lines.append("")
    if calibration_rows:
        lines.append("| m | k | n | n | median ms | effective throughput (TOPS) |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for item in calibration_rows:
            shape = item["shape"]
            lines.append(
                f"| {shape.m} | {shape.k} | {shape.n} | {item['count']} | "
                f"{_md_num(item['median_ms'])} | {_md_num(item['tops'])} |"
            )
        lines.append("")
        lines.append(
            f"Peak denominator: **{_md_num(peak, 3, ' TOPS')}**, measured from the "
            "same-run plain-int8 calibration records (not a vendor theoretical peak)."
        )
    else:
        lines.append(
            "No successful calibration samples were recorded; utilization percentages are blank."
        )
    lines.append("")

    lines.append("## Memory: persistent versus transient")
    lines.append("")
    lines.append(
        "Persistent bytes are recorded after `prepare`; transient bytes are peak "
        "allocator usage above the persistent allocation during each timed stage."
    )
    lines.append("")
    lines.append(
        "| op | m | k | n | stage | persistent allocated B | persistent reserved B | "
        "peak transient allocated B | peak transient reserved B |"
    )
    lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|")
    memory_rows = [
        row
        for row in rows
        if row["persistent_allocated_bytes"] is not None
        or row["transient_max_allocated_bytes"] is not None
    ]
    for row in memory_rows:
        lines.append(
            f"| {row['op']} | {row['m']} | {row['k']} | {row['n']} | "
            f"{_stage_label(row['stage'])} | {_fmt(row['persistent_allocated_bytes'])} | "
            f"{_fmt(row['persistent_reserved_bytes'])} | "
            f"{_fmt(row['transient_max_allocated_bytes'])} | "
            f"{_fmt(row['transient_max_reserved_bytes'])} |"
        )
    if not memory_rows:
        lines.append("| _no memory samples_ | | | | | | | | |")
    lines.append("")

    lines.append("## Setup versus per-job cost")
    lines.append("")
    lines.append(
        "One-time commitments (`L1_commit`, phase `setup`) are kept separate from the "
        "per-job timed stages above."
    )
    lines.append("")
    lines.append("| op | m | k | n | stage | phase | ms |")
    lines.append("|---|---:|---:|---:|---|---|---:|")
    setup_groups: dict[tuple[str, Shape], list[Any]] = defaultdict(list)
    for record in records:
        if _field(record, "phase") == "setup":
            stage = _field(record, "stage")
            shape = _field(record, "shape")
            if isinstance(stage, str) and isinstance(shape, Shape):
                setup_groups[(stage, shape)].append(record)
    for (stage, shape), group in sorted(
        setup_groups.items(), key=lambda item: (item[0][1].op, item[0][1].m, item[0][0])
    ):
        values = [
            value
            for record in group
            if _field(record, "status") == "ok"
            and (value := _finite_nonnegative(_field(record, "host_ms"))) is not None
        ]
        if not values:
            continue
        lines.append(
            f"| {shape.op} | {shape.m} | {shape.k} | {shape.n} | {stage} | setup | "
            f"{_md_num(float(statistics.median(values)))} |"
        )
    lines.append("")

    lines.append("## Forced-hit L3 proof work (separate from L2)")
    lines.append("")
    lines.append(
        "L3 proof generation and verification use the easiest target and are reported "
        "separately; they are never included in the steady-state L2 timings."
    )
    lines.append("")
    l3_records = [
        record
        for record in records
        if isinstance(_field(record, "stage"), str)
        and _field(record, "stage") in L3_STAGES
    ]
    if l3_records:
        lines.append(
            "| op | m | k | n | prove median ms | proof bytes | cert version | "
            "proof mode | verifier worker ms | verifier host ms | verifier RSS B | accepted | status |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|---|")
        grouped_l3: dict[tuple[Shape, str], list[Any]] = defaultdict(list)
        for record in l3_records:
            grouped_l3[(_field(record, "shape"), _field(record, "stage"))].append(record)
        for (shape, stage), group in sorted(
            grouped_l3.items(), key=lambda item: (item[0][0].op, item[0][0].m, item[0][1])
        ):
            if stage == "L3_prove":
                ok = [r for r in group if _field(r, "status") == "ok"]
                if ok:
                    elapsed = [
                        value
                        for record in ok
                        if (value := _finite_nonnegative(_field(record, "host_ms"))) is not None
                    ]
                    info = _field(ok[-1], "info") or {}
                    lines.append(
                        f"| {shape.op} | {shape.m} | {shape.k} | {shape.n} | "
                        f"{_md_num(float(statistics.median(elapsed))) if elapsed else ''} | "
                        f"{info.get('proof_bytes', '')} | {info.get('cert_version_name', '')} | "
                        f"{info.get('proof_mode', '')} | | | | | ok |"
                    )
                for record in group:
                    if _field(record, "status") == "blocked":
                        info = _field(record, "info") or {}
                        lines.append(
                            f"| {shape.op} | {shape.m} | {shape.k} | {shape.n} | | | | "
                            f"{info.get('proof_mode', '')} | | | | | blocked |"
                        )
                        lines.append("")
                        lines.append(
                            f"L3 proof generation blocked for {shape.op} m={shape.m}: "
                            f"{_field(record, 'detail')}"
                        )
            elif stage == "L3_verify":
                for record in group:
                    info = _field(record, "info") or {}
                    lines.append(
                        f"| {shape.op} | {shape.m} | {shape.k} | {shape.n} | | "
                        f"{info.get('proof_bytes', '')} | {info.get('cert_version_name', '')} | "
                        f"{info.get('proof_mode', '')} | "
                        f"{_md_num(_finite_nonnegative(info.get('worker_verify_ms')))} | "
                        f"{_md_num(_finite_nonnegative(_field(record, 'host_ms')))} | "
                        f"{info.get('maxrss_bytes', '')} | "
                        f"{info.get('accepted', _field(record, 'status') == 'ok')} | "
                        f"{_field(record, 'status')} |"
                    )
            elif stage == "L3_fixture_verify":
                for record in group:
                    info = _field(record, "info") or {}
                    lines.append(
                        f"| {shape.op} | {shape.m} | {shape.k} | {shape.n} | | "
                        f"{info.get('proof_bytes', '')} | {info.get('cert_version_name', '')} | "
                        f"{info.get('proof_mode', '')} | "
                        f"{_md_num(_finite_nonnegative(info.get('worker_verify_ms')))} | "
                        f"{_md_num(_finite_nonnegative(_field(record, 'host_ms')))} | "
                        f"{info.get('maxrss_bytes', '')} | "
                        f"{info.get('accepted', False)} | {_field(record, 'status')} |"
                    )
        lines.append("")
        blocker_ops = [op for op, stats in l3.items() if stats.get("blocked")]
        if blocker_ops:
            lines.append(
                "Blocked proof generation operations: " + ", ".join(sorted(blocker_ops))
            )
            lines.append("")
        fixture_records = [
            record for record in l3_records if _field(record, "stage") == "L3_fixture_verify"
        ]
        if fixture_records:
            lines.append(
                "Labelled fixture verification (checked-in v2 proof fixture; not a "
                "generated proof for the Qwen workload):"
            )
            for record in fixture_records:
                info = _field(record, "info") or {}
                lines.append(
                    f"- `{_field(record, 'shape').op}` m={_field(record, 'shape').m} "
                    f"k={_field(record, 'shape').k} n={_field(record, 'shape').n}: "
                    f"{info.get('proof_mode', 'fixture')}, {info.get('proof_bytes', '?')} proof bytes, "
                    f"fixture={info.get('fixture')}, detail: {_field(record, 'detail')}"
                )
            lines.append("")
    else:
        lines.append("No L3 proof or verifier records were recorded in this run.")
        lines.append("")

    lines.append("## Amortized expected cost at hypothetical hit rates")
    lines.append("")
    lines.append(
        "Extrapolation: L2 median ms plus `hit_rate * (L3 prover ms + L3 verifier ms)`. "
        "L3 is the separate forced-hit proof measurement. Blank cells mean proof or "
        "verifier measurements were unavailable or blocked."
    )
    lines.append("")
    header = "| op | m | k | n | L2 median ms | L3 prove ms | L3 verify ms | " + " | ".join(
        _rate_label(rate) for rate in rates
    ) + " |"
    lines.append(header)
    lines.append("|---|---:|---:|---:|---:|---:|---:|" + "---:|" * len(rates))
    l2_rows = [row for row in rows if row["stage"] == "L2"]
    for row in l2_rows:
        op_l3 = l3.get(row["op"]) or {}
        cells = [
            str(row["op"]),
            str(row["m"]),
            str(row["k"]),
            str(row["n"]),
            _md_num(row["median_ms"]),
            _md_num(op_l3.get("prove_ms")),
            _md_num(op_l3.get("verify_ms")),
        ]
        for rate in rates:
            column = f"amortized_{_rate_label(rate)}_ms"
            cells.append(_md_num(row.get(column), 6))
        lines.append("| " + " | ".join(cells) + " |")
    if not l2_rows:
        lines.append("| _none_ | | | | | | |" + " |" * len(rates))
    lines.append("")

    lines.append("## Per-token extrapolation from GEMM timings")
    lines.append("")
    lines.append(
        f"Extrapolation from measured GEMM timings, **not a serving measurement**. "
        f"Assumes 7 GEMMs per layer across {layers} layers plus one LM-head GEMM per token "
        f"(configured LM-head per-token factor {lm_head_per_token}); per-token values divide "
        "the measured batch timing by its token count."
    )
    lines.append("")
    lines.append(
        f"| m | stage | per-layer ms/token | {layers} layers ms/token | LM head ms/token | total extrapolated ms/token |"
    )
    lines.append("|---:|---|---:|---:|---:|---:|")
    if isinstance(ops, list) and ops:
        for stage in ("L0_int8", "L2"):
            for m in shapes_config.get("m_values", []):
                if isinstance(m, bool) or not isinstance(m, int) or m <= 0:
                    continue
                op_times: dict[str, float] = {}
                complete = True
                for item in ops:
                    if not isinstance(item, dict):
                        complete = False
                        break
                    op_name = item.get("op")
                    k = item.get("k")
                    n = item.get("n")
                    per = item.get("per_layer", 1)
                    if not isinstance(op_name, str) or not isinstance(k, int) or not isinstance(n, int):
                        complete = False
                        break
                    if per == 0:
                        continue
                    shape = Shape(op_name, m, k, n)
                    records_for_op = [
                        record
                        for record in records
                        if _field(record, "stage") == stage
                        and _field(record, "shape") == shape
                    ]
                    value = median_ms(records_for_op)
                    if value is None:
                        complete = False
                        break
                    op_times[op_name] = value
                if not complete or not op_times:
                    continue
                lm_timing = None
                for item in ops:
                    if not isinstance(item, dict) or item.get("per_layer", 1) != 0:
                        continue
                    op_name = item.get("op")
                    k = item.get("k")
                    n = item.get("n")
                    if not isinstance(op_name, str) or not isinstance(k, int) or not isinstance(n, int):
                        continue
                    lm_shape = Shape(op_name, m, k, n)
                    records_for_lm = [
                        record
                        for record in records
                        if _field(record, "stage") == stage
                        and _field(record, "shape") == lm_shape
                    ]
                    lm_timing = median_ms(records_for_lm)
                    if lm_timing is not None:
                        break
                if lm_timing is None:
                    continue
                extrapolated = per_token_ms(
                    op_times,
                    lm_head_ms=lm_timing,
                    layers=layers,
                    tokens=m,
                    per_layer=per_layer,
                    lm_head_per_token=lm_head_per_token,
                )
                lines.append(
                    f"| {m} | {_stage_label(stage)} | {_md_num(extrapolated['per_layer_ms'])} | "
                    f"{_md_num(extrapolated['all_layers_ms'])} | {_md_num(extrapolated['lm_head_ms'])} | "
                    f"{_md_num(extrapolated['total_ms'])} |"
                )
    else:
        lines.append("| | _no shape configuration in metadata_ | | | | |")
    lines.append("")
    lines.append(
        "These extrapolated per-token figures come only from isolated GEMM timings; "
        "they are not a serving latency model or evidence of useful-work inference."
    )
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def write_report(run_dir: Path) -> tuple[Path, Path]:
    """Write ``summary.csv`` and ``summary.md`` for a run directory."""
    run_dir = Path(run_dir)
    metadata, records, issues = _load_run(run_dir)
    if issues:
        # A report may still be useful for a partial run, but keep going only if
        # samples were readable; otherwise write an explicit error report.
        fatal = [issue for issue in issues if "samples.jsonl" in issue or "metadata.json" in issue]
        if fatal:
            raise ValueError("; ".join(fatal))
    rows, peak, calibration_rows, l3 = _summary_rows(records, metadata)
    csv_path = run_dir / "summary.csv"
    md_path = run_dir / "summary.md"
    _write_summary_csv(csv_path, rows, metadata)
    _write_summary_markdown(
        md_path, metadata, records, rows, peak, calibration_rows, l3
    )
    return csv_path, md_path


def _normalize_records_for_validation(raw_records: list[Any]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for record in raw_records:
        if isinstance(record, dict):
            normalized.append(record)
        else:
            normalized.append(
                {
                    "stage": _field(record, "stage"),
                    "shape": _field(record, "shape"),
                    "repeat": _field(record, "repeat"),
                    "phase": _field(record, "phase"),
                    "status": _field(record, "status"),
                    "host_ms": _field(record, "host_ms"),
                    "gpu_ms": _field(record, "gpu_ms"),
                    "detail": _field(record, "detail", ""),
                    "key_hex": _field(record, "key_hex"),
                    "memory": _field(record, "memory"),
                    "info": _field(record, "info") or {},
                }
            )
    return normalized


def validate_run(run_dir: Path) -> list[str]:
    """Return a list of validity problems; an empty list means the run is valid."""
    run_dir = Path(run_dir)
    metadata, records, issues = _load_run(run_dir)
    if not isinstance(metadata, dict):
        metadata = {}

    for field_name in REQUIRED_METADATA_FIELDS:
        if field_name not in metadata or metadata[field_name] in (None, "", [], {}):
            issues.append(f"metadata missing required field: {field_name}")
    for field_name in HASH_FIELDS:
        value = metadata.get(field_name)
        if not isinstance(value, str) or len(value) != 64 or any(
            char not in "0123456789abcdef" for char in value.lower()
        ):
            issues.append(f"metadata field {field_name} is not a 64-hex digest")
    gpu = metadata.get("gpu")
    if not isinstance(gpu, dict):
        issues.append("metadata gpu identity is missing or not an object")
    else:
        for field_name in REQUIRED_GPU_FIELDS:
            if gpu.get(field_name) in (None, ""):
                issues.append(f"metadata gpu missing field: {field_name}")
        if not isinstance(gpu.get("compute_processes"), list):
            issues.append("metadata gpu missing compute process list")
    versions = metadata.get("versions")
    if not isinstance(versions, dict):
        issues.append("metadata versions are missing or not an object")
    else:
        for field_name in REQUIRED_VERSION_FIELDS:
            if versions.get(field_name) in (None, ""):
                issues.append(f"metadata versions missing field: {field_name}")
    if not isinstance(metadata.get("proof_mode"), str) or not metadata.get("proof_mode"):
        issues.append("metadata proof_mode is missing")

    normalized = _normalize_records_for_validation(records)

    # Duplicate sample keys are never allowed.
    seen_keys: set[tuple[Any, Any, Any]] = set()
    duplicate_keys: set[tuple[Any, Any, Any]] = set()
    for record in normalized:
        shape = record.get("shape")
        key = (record.get("stage"), shape, record.get("repeat"))
        if key in seen_keys:
            duplicate_keys.add(key)
        seen_keys.add(key)
    for stage, shape, repeat in sorted(
        duplicate_keys,
        key=lambda k: (str(k[0]), getattr(k[1], "op", ""), getattr(k[1], "m", 0), str(k[2])),
    ):
        shape_text = (
            f"{shape.op} m={shape.m} k={shape.k} n={shape.n}"
            if isinstance(shape, Shape)
            else str(shape)
        )
        issues.append(f"duplicate sample key: stage={stage} shape={shape_text} repeat={repeat}")

    # Every configured shape must have at least one terminal status record.
    shapes_config = None
    raw_shapes = metadata.get("shapes_config")
    if isinstance(raw_shapes, dict):
        try:
            shapes_config = load_shapes_dict(raw_shapes)
        except ValueError as exc:
            issues.append(f"metadata shapes_config invalid: {exc}")
    if shapes_config is not None:
        present_shapes = {
            record.get("shape")
            for record in normalized
            if record.get("status") in TERMINAL_STATUSES
            and isinstance(record.get("shape"), Shape)
        }
        try:
            configured = list(iter_shapes(shapes_config))
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(f"metadata shapes_config cannot be iterated: {exc}")
            configured = []
        for shape in configured:
            if shape not in present_shapes:
                issues.append(
                    f"configured shape missing terminal status: "
                    f"{shape.op} m={shape.m} k={shape.k} n={shape.n}"
                )

    # A measured plain-int8 calibration peak must come from this same run.
    exp_config = _experiment_config(metadata)
    calibration_shapes = exp_config.get("calibration_shapes") or []
    has_calibration = False
    if isinstance(calibration_shapes, list):
        for dims in calibration_shapes:
            if (
                isinstance(dims, (list, tuple))
                and len(dims) == 3
                and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in dims)
            ):
                calibration_shape = Shape("calibration", dims[0], dims[1], dims[2])
                if any(
                    record.get("stage") == "L0_int8"
                    and record.get("shape") == calibration_shape
                    and record.get("phase") == "timed"
                    and record.get("status") == "ok"
                    for record in normalized
                ):
                    has_calibration = True
                    break
    elif not calibration_shapes:
        # Older/synthetic metadata may omit calibration configuration; accept if
        # at least one calibration timed sample exists.
        has_calibration = any(
            isinstance(record.get("shape"), Shape)
            and record["shape"].op == "calibration"
            and record.get("stage") == "L0_int8"
            and record.get("phase") == "timed"
            and record.get("status") == "ok"
            for record in normalized
        )
    if not has_calibration:
        issues.append(
            "no successful same-run plain-int8 calibration sample for utilization denominators"
        )

    forbidden_l2_info = {
        "proof_bytes",
        "worker_verify_ms",
        "maxrss_bytes",
        "accepted",
        "proof_mode",
        "cert_version",
        "cert_version_name",
        "plain_proof",
        "opened_block",
        "zk_prove",
    }
    for record in normalized:
        stage = record.get("stage")
        phase = record.get("phase")
        info = record.get("info")
        if not isinstance(info, dict):
            info = {}
        detail = str(record.get("detail") or "")
        if isinstance(stage, str) and stage.startswith("L3_"):
            if phase != "l3":
                issues.append(f"L3 record has phase {phase!r}, expected 'l3' (stage={stage})")
        if phase == "l3" and not (isinstance(stage, str) and stage.startswith("L3_")):
            issues.append(f"l3 phase record has non-L3 stage {stage!r}")
        if stage == "L2":
            if phase == "l3":
                issues.append("L3 timed work appears inside an L2 record")
            leaked = sorted(key for key in forbidden_l2_info if key in info)
            if leaked:
                issues.append(
                    "L3 proof/verifier fields appear inside an L2 record: "
                    + ", ".join(leaked)
                )
            substage = info.get("substage_ms")
            if isinstance(substage, dict):
                proof_substages = [
                    key
                    for key in substage
                    if any(marker in str(key).lower() for marker in ("proof", "zk", "verif"))
                ]
                if proof_substages:
                    issues.append(
                        "L3 proof substage timing appears inside an L2 record: "
                        + ", ".join(sorted(proof_substages))
                    )
            if info.get("expect_hit") is True or info.get("target") == (1 << 256) - 1:
                issues.append("forced-hit target work appears inside an L2 record")

        if stage == "L3_fixture_verify" and info.get("fixture") is not True:
            issues.append("fixture verification record is not labelled fixture=true")
        if stage == "L3_prove" and (
            info.get("fixture") is True
            or str(info.get("proof_mode", "")).lower().startswith("fixture")
        ):
            issues.append("generated L3_prove record is mislabelled as fixture proof work")

        # No accepted verifier verdict may come from a failed worker process.
        if stage in ("L3_verify", "L3_fixture_verify"):
            accepted = info.get("accepted")
            if accepted is None and isinstance(info.get("verdict"), dict):
                accepted = info["verdict"].get("accepted")
            failure_text = (detail + " " + str(info.get("reason", ""))).lower()
            markers = [marker for marker in _FAILED_VERIFIER_MARKERS if marker in failure_text]
            process_failed = (
                info.get("process_failed") is True
                or info.get("returncode") not in (None, 0)
                or info.get("exit_code") not in (None, 0)
            )
            if accepted is True and (
                record.get("status") != "ok" or process_failed or markers
            ):
                issues.append(
                    f"accepted verifier response recorded from a failed process "
                    f"(stage={stage}, status={record.get('status')!r})"
                )
            if accepted is True and stage == "L3_verify" and info.get("worker_verify_ms") is None:
                issues.append(
                    "accepted L3_verify record is missing worker_verify_ms"
                )

    # Deduplicate issue strings while preserving the first-seen order.
    deduped: list[str] = []
    seen_issues: set[str] = set()
    for issue in issues:
        if issue not in seen_issues:
            seen_issues.add(issue)
            deduped.append(issue)
    return deduped


__all__ = [
    "amortized_ms",
    "median_ms",
    "per_token_ms",
    "ratio",
    "throughput_tops",
    "validate_run",
    "write_report",
]
