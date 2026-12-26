import pytest
import torch

from pouw_bench.coordinator import Coordinator
from pouw_bench.pearl_backend import PearlBackend
from pouw_bench.records import EASIEST_TARGET, HARDEST_TARGET, Shape, Verdict, VerifierResponse

TINY = Shape(op="tiny", m=128, k=256, n=128)


@pytest.fixture
def backend():
    return PearlBackend()


def test_new_job_rejects_invalid_key_length(backend):
    for key in (b"", b"\x00" * 31, b"\x00" * 33):
        with pytest.raises(ValueError):
            backend.new_job(TINY, key=key, target=HARDEST_TARGET)


def test_new_job_rejects_out_of_range_target(backend):
    for target in (-1, 1 << 256):
        with pytest.raises(ValueError):
            backend.new_job(TINY, key=b"\x11" * 32, target=target)


@pytest.mark.gpu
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
    assert l0.artifact.context_only is False
    assert l2.artifact.target_met is False
    assert l2.artifact.opened_block is None
    assert len(bytes.fromhex(l2.artifact.transcript)) == 64


@pytest.mark.gpu
def test_randomized_key_changes_transcript_and_still_denoises(backend):
    shape = Shape(op="tiny", m=128, k=256, n=128)
    jobs = [backend.new_job(shape, key=bytes([k]) * 32, target=HARDEST_TARGET) for k in (17, 18)]
    for job in jobs:
        backend.prepare(job)
    results = [backend.run_l2(job) for job in jobs]
    assert all(r.artifact.output.equal(backend.reference_output(j)) for r, j in zip(results, jobs))
    assert results[0].artifact.transcript != results[1].artifact.transcript


@pytest.mark.gpu
def test_forced_hit_returns_opened_information(backend):
    shape = Shape(op="tiny", m=128, k=256, n=128)
    job = backend.new_job(shape, key=b"\x22" * 32, target=EASIEST_TARGET)
    backend.prepare(job)
    result = backend.run_l2(job)
    assert result.status == "ok"
    assert result.artifact.target_met is True
    assert torch.equal(result.artifact.output, backend.reference_output(job))
    opened = result.artifact.opened_block
    assert opened is not None
    assert len(opened.a_row_indices) == 16
    assert len(opened.b_column_indices) == 16
    assert opened.noise_rank == 128
    assert len(bytes.fromhex(opened.commitment_a_hex)) == 32
    assert len(bytes.fromhex(opened.commitment_b_hex)) == 32


@pytest.mark.gpu
def test_l0_bf16_produces_context_result(backend):
    shape = Shape(op="tiny", m=128, k=256, n=128)
    job = backend.new_job(shape, key=b"\x33" * 32, target=HARDEST_TARGET)
    backend.prepare(job)
    result = backend.run_l0_bf16(job)
    assert result.status == "ok"
    assert result.artifact.context_only is True
    assert result.artifact.kind == "bf16"
    assert result.artifact.output.shape == (shape.m, shape.n)
    assert result.artifact.output.dtype == torch.bfloat16
    expected = backend.reference_output(job)
    torch.testing.assert_close(
        result.artifact.output.float(),
        expected.to(device=result.artifact.output.device).float(),
        rtol=1e-2,
        atol=1e-1,
    )


@pytest.mark.gpu
def test_l1_methods_return_ok_without_noised_gemm_artifact(backend):
    shape = Shape(op="tiny", m=128, k=256, n=128)
    job = backend.new_job(shape, key=b"\x44" * 32, target=HARDEST_TARGET)
    backend.prepare(job)
    results = {
        "commit": backend.run_l1_commit(job),
        "tensor_hash": backend.run_l1_tensor_hash(job),
        "noise": backend.run_l1_noise(job),
    }
    for name, result in results.items():
        assert result.status == "ok", f"{name}: {result.detail}"
        assert result.artifact is not None
        assert not hasattr(result.artifact, "output"), name
        assert not hasattr(result.artifact, "transcript"), name

    commit = results["commit"].artifact
    assert len(bytes.fromhex(commit.noise_seed_a_hex)) == 32
    assert len(bytes.fromhex(commit.noise_seed_b_hex)) == 32
    hashes = results["tensor_hash"].artifact
    assert len(bytes.fromhex(hashes.a_root_hex)) == 32
    assert len(bytes.fromhex(hashes.b_root_hex)) == 32
    noise = results["noise"].artifact
    assert noise.shapes["E_AL"] == [shape.m, 128]
    assert noise.shapes["E_AR"] == [128, shape.k]
    assert noise.shapes["E_BL"] == [shape.k, 128]
    assert noise.shapes["E_BR"] == [128, shape.n]


@pytest.mark.gpu
def test_too_small_positive_shape_is_unsupported(backend):
    shape = Shape(op="tiny", m=64, k=256, n=128)
    job = backend.new_job(shape, key=b"\x55" * 32, target=HARDEST_TARGET)
    backend.prepare(job)
    result = backend.run_l2(job)
    assert result.status == "unsupported"
    assert result.artifact is None
    assert result.detail


@pytest.mark.gpu
def test_pearl_validation_rejection_becomes_unsupported(backend, monkeypatch):
    from miner_base.noisy_gemm import NoisyGemm

    def reject(*args, **kwargs):
        raise ValueError("shape rejected by pinned Pearl validation")

    monkeypatch.setattr(NoisyGemm, "noisy_gemm", reject)
    job = backend.new_job(TINY, key=b"\x66" * 32, target=HARDEST_TARGET)
    backend.prepare(job)
    result = backend.run_l2(job)
    assert result.status == "unsupported"
    assert result.artifact is None
    assert "shape rejected by pinned Pearl validation" in result.detail


@pytest.mark.gpu
def test_unexpected_runtime_failure_becomes_error(backend, monkeypatch):
    from miner_base.noisy_gemm import NoisyGemm

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic unexpected failure")

    monkeypatch.setattr(NoisyGemm, "noisy_gemm", fail)
    job = backend.new_job(TINY, key=b"\x77" * 32, target=HARDEST_TARGET)
    backend.prepare(job)
    result = backend.run_l2(job)
    assert result.status == "error"
    assert result.artifact is None
    assert "synthetic unexpected failure" in result.detail


@pytest.mark.gpu
def test_l0_pinned_validation_rejection_becomes_unsupported(backend, monkeypatch):
    import pearl_gemm

    def reject(*args, **kwargs):
        raise ValueError("kernel rejects this shape")

    monkeypatch.setattr(pearl_gemm, "gemm", reject)
    job = backend.new_job(TINY, key=b"\x88" * 32, target=HARDEST_TARGET)
    backend.prepare(job)
    result = backend.run_l0_int8(job)
    assert result.status == "unsupported"
    assert result.artifact is None
    assert "kernel rejects this shape" in result.detail


@pytest.mark.gpu
def test_fixed_key_gives_same_public_inputs_and_different_key_differs(backend):
    first = backend.new_job(TINY, key=b"\x11" * 32, target=HARDEST_TARGET)
    second = backend.new_job(TINY, key=b"\x11" * 32, target=HARDEST_TARGET)
    other = backend.new_job(TINY, key=b"\x12" * 32, target=HARDEST_TARGET)
    assert first.public_inputs == second.public_inputs
    assert first.public_inputs["commitment_a_hex"] != other.public_inputs["commitment_a_hex"]
    assert first.public_inputs["commitment_b_hex"] != other.public_inputs["commitment_b_hex"]

    backend.prepare(first)
    backend.prepare(second)
    backend.prepare(other)
    assert torch.equal(backend.reference_output(first), backend.reference_output(second))
    assert not torch.equal(backend.reference_output(first), backend.reference_output(other))


@pytest.mark.gpu
def test_prepare_caches_under_coordinator_final_job_id(backend):
    coordinator = Coordinator(
        backend,
        lambda request: VerifierResponse(Verdict(True, "ok"), None, None),
    )
    key = b"\x99" * 32
    job = coordinator.new_job(TINY, hit=False, key=key)
    assert job.job_id != "placeholder"
    backend.prepare(job)
    expected = backend.reference_output(job)
    result = backend.run_l2(job)
    assert result.status == "ok"
    assert torch.equal(result.artifact.output, expected)
