import time

import pytest
import torch

from pouw_bench.timing import gpu_identity, memory_snapshot, timed


def test_host_timing_reports_at_least_two_ms():
    result = timed(lambda: time.sleep(0.002), cuda=False)
    assert result.host_ms >= 2.0
    assert result.gpu_ms is None


def test_host_timing_returns_function_value():
    result = timed(lambda: 41 + 1, cuda=False)
    assert result.value == 42
    assert result.host_ms >= 0
    assert result.gpu_ms is None


def test_memory_snapshot_has_required_nonnegative_integer_keys():
    snapshot = memory_snapshot()
    assert set(snapshot) == {"allocated", "reserved", "max_allocated", "max_reserved"}
    for value in snapshot.values():
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value >= 0


@pytest.mark.gpu
def test_gpu_timing_brackets_torch_operation():
    a = torch.randn((1024, 1024), device="cuda", dtype=torch.float32)
    b = torch.randn((1024, 1024), device="cuda", dtype=torch.float32)
    result = timed(lambda: torch.mm(a, b), cuda=True)
    assert result.host_ms > 0
    assert result.gpu_ms is not None and result.gpu_ms > 0
    assert result.value.shape == (1024, 1024)
    torch.cuda.synchronize()


@pytest.mark.gpu
def test_gpu_identity_reports_device_fields_and_process_list():
    identity = gpu_identity()
    assert isinstance(identity, dict)
    assert "name" in identity
    assert "uuid" in identity
    assert "driver_version" in identity
    assert "max_sm_clock_mhz" in identity
    assert "power_limit_w" in identity
    assert isinstance(identity.get("compute_processes"), list)
