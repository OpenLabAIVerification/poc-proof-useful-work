import pearl_mining
import pytest

from pouw_bench.pearl_backend import PearlBackend
from pouw_bench.records import EASIEST_TARGET, Shape
from pouw_bench.verifier_process import run_verifier

pytestmark = pytest.mark.gpu

L3_SHAPE = Shape(op="l3_provable", m=128, k=2048, n=128)


def test_forced_hit_proof_is_accepted_by_real_worker():
    backend = PearlBackend()
    job = backend.new_job(L3_SHAPE, key=b"\x42" * 32, target=EASIEST_TARGET)
    backend.prepare(job)
    l2 = backend.run_l2(job)
    assert l2.status == "ok", l2.detail
    assert l2.artifact is not None and l2.artifact.target_met is True

    l3 = backend.run_l3_prove(job, l2)
    assert l3.status == "ok", l3.detail
    artifact = l3.artifact
    assert artifact is not None
    assert artifact.proof_bytes > 0
    assert len(bytes.fromhex(artifact.public_data_hex)) == pearl_mining.PUBLICDATA_SIZE
    assert len(bytes.fromhex(artifact.proof_data_hex)) > 0
    assert artifact.proof_bytes == len(bytes.fromhex(artifact.public_data_hex)) + len(
        bytes.fromhex(artifact.proof_data_hex)
    )
    assert artifact.cert_version == pearl_mining.CERT_VERSION_ZK_V3
    assert artifact.cert_version_name == "CERT_VERSION_ZK_V3"
    assert artifact.proof_mode == "zk_v3_dense"

    request = backend.verification_request(job, l3)
    response = run_verifier(request)
    assert response.verdict.accepted is True, response.verdict.reason
    assert response.worker_verify_ms is not None and response.worker_verify_ms >= 0
    assert response.maxrss_bytes is not None and response.maxrss_bytes > 0


def test_fixture_verification_is_labelled_and_valid():
    from pouw_bench.fixture_proof import verify_fixture

    verdict, proof_size, verify_ms = verify_fixture()
    assert verdict.accepted is True, verdict.reason
    assert proof_size > 0
    assert verify_ms >= 0
    assert "fixture" in verdict.reason.lower()
