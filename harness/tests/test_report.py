import csv
import json
from pathlib import Path

import pytest

from pouw_bench.records import Shape, canonical_json
from pouw_bench.report import (
    amortized_ms,
    median_ms,
    per_token_ms,
    ratio,
    throughput_tops,
    validate_run,
    write_report,
)
from pouw_bench.runner import SampleRecord

ROOT = Path(__file__).resolve().parents[2]
FIXED_KEY_HEX = "11" * 32


def rec(
    stage: str,
    shape: Shape,
    *,
    phase: str = "timed",
    status: str = "ok",
    host_ms: float | None = 1.0,
    gpu_ms: float | None = None,
    repeat: int = 0,
    detail: str = "",
    memory: dict | None = None,
    info: dict | None = None,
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
        key_hex=FIXED_KEY_HEX,
        memory=memory,
        info=dict(info or {}),
    )


def shapes_config(ops=None, m_values=None) -> dict:
    if ops is None:
        ops = [
            {"op": "q_proj", "k": 5120, "n": 5120, "per_layer": 1},
            {"op": "k_proj", "k": 5120, "n": 1024, "per_layer": 1},
            {"op": "v_proj", "k": 5120, "n": 1024, "per_layer": 1},
            {"op": "o_proj", "k": 5120, "n": 5120, "per_layer": 1},
            {"op": "gate_proj", "k": 5120, "n": 27648, "per_layer": 1},
            {"op": "up_proj", "k": 5120, "n": 27648, "per_layer": 1},
            {"op": "down_proj", "k": 27648, "n": 5120, "per_layer": 1},
            {"op": "lm_head", "k": 5120, "n": 152064, "per_layer": 0},
        ]
    if m_values is None:
        m_values = [128]
    return {
        "model": "Qwen2.5-32B-Instruct",
        "provenance": {"note": "test"},
        "layers": 64,
        "lm_head_per_token": 1,
        "m_values": m_values,
        "ops": ops,
    }


def metadata(shapes=None) -> dict:
    if shapes is None:
        shapes = shapes_config()
    return {
        "schema_version": 1,
        "run_id": "test-run",
        "started_utc": "2026-12-15T00:00:00Z",
        "git_commit": "abc123",
        "pearl_commit": "42dcf7777af880e4de14fe8334b35a76080aa64c",
        "uv_lock_sha256": "0" * 64,
        "config_sha256": "0" * 64,
        "shapes_sha256": "0" * 64,
        "toolchain_sha256": "0" * 64,
        "gpu": {
            "name": "NVIDIA H100 NVL",
            "uuid": "GPU-00000000",
            "driver_version": "595.91.07",
            "memory_total_mib": 95830,
            "max_sm_clock_mhz": 1785,
            "power_limit_w": 400,
            "compute_processes": [],
        },
        "versions": {
            "python": "3.12.12",
            "torch": "2.11.0",
            "cuda": "13.0",
            "cuda_toolkit": "13.0.3",
            "rustc": "rustc 1.0",
        },
        "proof_mode": "zk_v3_dense",
        "experiment_config": {
            "fixed_key_hex": FIXED_KEY_HEX,
            "warmup_repeats": 1,
            "measured_repeats": 2,
            "l3_m_values": [64],
            "l3_repeats": 1,
            "calibration_shapes": [[4096, 4096, 4096]],
            "hit_rates": [1e-9, 1e-6, 1e-4],
        },
        "shapes_config": shapes,
    }


def write_run(tmp_path: Path, records: list[SampleRecord], meta: dict | None = None) -> Path:
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata() if meta is None else meta, sort_keys=True), encoding="utf-8"
    )
    (run_dir / "samples.jsonl").write_text(
        "".join(canonical_json(record) + "\n" for record in records),
        encoding="utf-8",
    )
    return run_dir


def sample_records() -> list[SampleRecord]:
    shape = Shape("q_proj", 128, 5120, 5120)
    calibration = Shape("calibration", 4096, 4096, 4096)
    l3_shape = Shape("q_proj", 64, 5120, 5120)
    return [
        rec("L0_int8", shape, phase="warmup", host_ms=5.0, gpu_ms=4.0, repeat=0),
        rec("L0_int8", shape, host_ms=10.0, gpu_ms=9.0, repeat=1),
        rec("L0_int8", shape, host_ms=14.0, gpu_ms=13.0, repeat=2),
        rec("L0_int8", shape, status="error", host_ms=99.0, repeat=3),
        rec(
            "L1_commit",
            shape,
            phase="setup",
            host_ms=7.0,
            memory={"allocated": 10, "reserved": 20, "max_allocated": 10, "max_reserved": 20},
            info={
                "persistent_memory": {
                    "allocated": 100,
                    "reserved": 200,
                    "max_allocated": 100,
                    "max_reserved": 200,
                }
            },
        ),
        rec(
            "L0_bf16",
            shape,
            host_ms=6.0,
            gpu_ms=5.0,
            repeat=1,
            memory={"allocated": 10, "reserved": 20, "max_allocated": 300, "max_reserved": 400},
            info={
                "persistent_memory": {
                    "allocated": 100,
                    "reserved": 200,
                    "max_allocated": 100,
                    "max_reserved": 200,
                }
            },
        ),
        rec("L2", shape, host_ms=20.0, repeat=1),
        rec(
            "L2",
            shape,
            status="unsupported",
            host_ms=0.0,
            phase="gate",
            repeat=0,
            detail="no kernel",
        ),
        rec(
            "L3_prove",
            l3_shape,
            phase="l3",
            host_ms=100.0,
            info={
                "proof_bytes": 59724,
                "cert_version": 3,
                "cert_version_name": "CERT_VERSION_ZK_V3",
                "proof_mode": "zk_v3_dense",
            },
        ),
        rec(
            "L3_verify",
            l3_shape,
            phase="l3",
            host_ms=40.0,
            info={
                "accepted": True,
                "reason": "Verified",
                "worker_verify_ms": 30.0,
                "maxrss_bytes": 2048,
                "proof_bytes": 59724,
                "proof_mode": "zk_v3_dense",
            },
        ),
        rec("L0_int8", calibration, host_ms=1000.0, repeat=1),
        rec("L0_int8", calibration, phase="warmup", host_ms=900.0, repeat=0),
    ]


def test_helper_math():
    shape = Shape("op", 128, 256, 128)
    warmup = rec("L0_int8", shape, phase="warmup", host_ms=1.0)
    timed_10 = rec("L0_int8", shape, host_ms=10.0)
    timed_14 = rec("L0_int8", shape, host_ms=14.0, repeat=1)
    error = rec("L0_int8", shape, status="error", host_ms=99.0, repeat=2)
    assert median_ms([warmup, timed_10, timed_14, error]) == 12.0
    assert median_ms([warmup, error]) is None
    # 1.0 ms for a 4096^3 GEMM is 1000x the work of 1 second at 0.1374 TOPS.
    assert throughput_tops(4096, 4096, 4096, 1000.0) == pytest.approx(2 * 4096**3 / 1e12)
    assert throughput_tops(4096, 4096, 4096, 1.0) == pytest.approx(2 * 4096**3 / 1e9)
    assert ratio(15.0, 10.0) == pytest.approx(1.5)
    assert ratio(15.0, None) is None
    assert ratio(15.0, 0.0) is None
    assert amortized_ms(10.0, 1000.0, 20.0, 1e-6) == pytest.approx(10.00102)


def test_per_token_extrapolation_sums_seven_gemms_per_layer_and_lm_head():
    op_ms = {
        "q_proj": 1.0,
        "k_proj": 1.0,
        "v_proj": 1.0,
        "o_proj": 1.0,
        "gate_proj": 1.0,
        "up_proj": 1.0,
        "down_proj": 1.0,
    }
    result = per_token_ms(op_ms, lm_head_ms=2.0, layers=64, tokens=1)
    assert result["per_layer_ms"] == pytest.approx(7.0)
    assert result["all_layers_ms"] == pytest.approx(448.0)
    assert result["lm_head_ms"] == pytest.approx(2.0)
    assert result["total_ms"] == pytest.approx(450.0)


def test_write_report_uses_only_timed_ok_for_stats_and_marks_missing_values_blank(tmp_path):
    run_dir = write_run(tmp_path, sample_records())
    write_report(run_dir)

    with (run_dir / "summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    q_l0 = [
        row
        for row in rows
        if row["stage"] == "L0_int8" and row["op"] == "q_proj" and row["m"] == "128"
    ]
    assert len(q_l0) == 1
    row = q_l0[0]
    assert row["status"] == "ok"
    assert int(row["count"]) == 2
    assert float(row["median_ms"]) == pytest.approx(12.0)
    assert float(row["p10_ms"]) == pytest.approx(10.4)
    assert float(row["p90_ms"]) == pytest.approx(13.6)
    assert float(row["min_ms"]) == pytest.approx(10.0)
    assert float(row["max_ms"]) == pytest.approx(14.0)
    assert float(row["throughput_tops"]) == pytest.approx(throughput_tops(128, 5120, 5120, 12.0))
    assert float(row["peak_percent"]) > 0

    q_l2 = [
        row for row in rows if row["stage"] == "L2" and row["op"] == "q_proj" and row["m"] == "128"
    ]
    # The unsupported gate record for L2 must not create a timed result or zero.
    assert len(q_l2) == 1
    assert int(q_l2[0]["count"]) == 1
    assert float(q_l2[0]["median_ms"]) == pytest.approx(20.0)

    bf16 = [row for row in rows if row["stage"] == "L0_bf16"][0]
    assert bf16["peak_percent"] == ""
    assert bf16["context_only"] == "true"

    # A run missing L0 has a blank L2/L0 ratio, not zero.
    l2_only_records = [
        record
        for record in sample_records()
        if record.stage
        not in {
            "L0_int8",
            "L0_bf16",
            "L1_commit",
            "L1_tensor_hash",
            "L1_noise",
            "L3_prove",
            "L3_verify",
        }
    ]
    l2_only = write_run(tmp_path / "l0-missing", l2_only_records)
    # It needs calibration L0 for validation/peak; add it back only under calibration.
    calibration = Shape("calibration", 4096, 4096, 4096)
    with (l2_only / "samples.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(canonical_json(rec("L0_int8", calibration, host_ms=1000.0)) + "\n")
    write_report(l2_only)
    with (l2_only / "summary.csv").open(encoding="utf-8", newline="") as handle:
        l2_rows = [r for r in csv.DictReader(handle) if r["stage"] == "L2"]
    assert l2_rows[0]["ratio_to_l0"] == ""

    markdown = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "CPU reference implementations" in markdown
    assert "isolated stage/proof measurements" in markdown
    assert "single-GPU kernel/proof measurements" not in markdown
    assert "effective throughput" in markdown.lower()
    assert "verifier" in markdown.lower()
    assert "L0_bf16" in markdown and "context only" in markdown.lower()
    assert "extrapolation" in markdown.lower()
    assert "64 layers" in markdown.lower()
    assert "L3" in markdown
    assert "59724" in markdown
    assert "serving overhead" not in markdown.lower()
    assert "verified inference" not in markdown.lower()
    assert "arena slack" not in markdown.lower()


def test_blocked_l3_yields_blank_amortized_values(tmp_path):
    records = sample_records()
    l3_shape = Shape("q_proj", 64, 5120, 5120)
    records = [record for record in records if record.stage not in {"L3_prove", "L3_verify"}]
    records.append(
        rec(
            "L3_prove",
            l3_shape,
            phase="l3",
            status="blocked",
            host_ms=None,
            detail="proof generation blocked",
        )
    )
    run_dir = write_run(tmp_path, records)
    write_report(run_dir)
    markdown = (run_dir / "summary.md").read_text(encoding="utf-8")
    assert "blocked" in markdown.lower()
    with (run_dir / "summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert all(not row.get("amortized_1e-06_ms", "") for row in rows)


def test_validate_run_accepts_valid_run_and_reports_specific_problems(tmp_path):
    single_op = shapes_config(
        ops=[{"op": "q_proj", "k": 5120, "n": 5120, "per_layer": 1}],
        m_values=[128],
    )
    valid = write_run(tmp_path, sample_records(), metadata(single_op))
    assert validate_run(valid) == []

    bad_meta = metadata()
    del bad_meta["pearl_commit"]
    missing_meta_dir = write_run(tmp_path / "missing-meta", sample_records(), bad_meta)
    issues = validate_run(missing_meta_dir)
    assert any("pearl_commit" in issue for issue in issues)

    duplicate_dir = write_run(tmp_path / "duplicate", sample_records())
    with (duplicate_dir / "samples.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(canonical_json(sample_records()[0]) + "\n")
    issues = validate_run(duplicate_dir)
    assert any("duplicate" in issue.lower() for issue in issues)

    l3_in_l2 = sample_records()
    shape = Shape("q_proj", 128, 5120, 5120)
    l3_in_l2.append(
        rec(
            "L2",
            shape,
            host_ms=1.0,
            repeat=7,
            info={"proof_bytes": 59724, "worker_verify_ms": 2.0},
        )
    )
    l3_in_l2_dir = write_run(tmp_path / "l3-in-l2", l3_in_l2)
    issues = validate_run(l3_in_l2_dir)
    assert any("L3" in issue and "L2" in issue for issue in issues)

    failed_verifier = sample_records()
    failed_verifier.append(
        rec(
            "L3_verify",
            Shape("q_proj", 64, 5120, 5120),
            phase="l3",
            status="ok",
            host_ms=1.0,
            detail="verifier process exited with status 1: boom",
            repeat=1,
            info={"accepted": True, "worker_verify_ms": None, "maxrss_bytes": None},
        )
    )
    failed_verifier_dir = write_run(tmp_path / "failed-verifier", failed_verifier)
    issues = validate_run(failed_verifier_dir)
    assert any("accepted" in issue.lower() and "verifier" in issue.lower() for issue in issues)

    missing_shape = write_run(
        tmp_path / "missing-shape",
        sample_records(),
        metadata(
            shapes_config(
                ops=[
                    {"op": "q_proj", "k": 5120, "n": 5120, "per_layer": 1},
                    {"op": "o_proj", "k": 5120, "n": 5120, "per_layer": 1},
                ],
                m_values=[128],
            )
        ),
    )
    issues = validate_run(missing_shape)
    assert any("o_proj" in issue and "missing" in issue.lower() for issue in issues)


def test_results_readme_documents_kept_and_unkept_artifacts():
    readme = (ROOT / "results" / "README.md").read_text(encoding="utf-8")
    assert "samples.jsonl" in readme
    assert "metadata.json" in readme
    assert "summary" in readme.lower()
    assert "NOTE.md" in readme
    assert "proof binaries" in readme.lower()
