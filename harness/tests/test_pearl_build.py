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

    m, k, n = 128, 128, 256
    a = torch.randint(-1, 2, (m, k), dtype=torch.int8, device="cuda")
    b = torch.randint(-1, 2, (n, k), dtype=torch.int8, device="cuda")
    a_scales = torch.ones((m,), dtype=torch.float32, device="cuda")
    b_scales = torch.ones((n,), dtype=torch.float32, device="cuda")
    out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")

    gemm(a, b, a_scales, b_scales, out)
    torch.cuda.synchronize()

    expected = torch.matmul(a.cpu().to(torch.int32), b.cpu().T.to(torch.int32))
    assert torch.equal(out.cpu().to(torch.int32), expected)
