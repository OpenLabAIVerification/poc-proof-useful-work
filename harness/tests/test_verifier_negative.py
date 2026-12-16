import base64
import copy
import json

import blake3
import pearl_mining
import pytest

from pouw_bench.pearl_backend import PearlBackend
from pouw_bench.records import (
    EASIEST_TARGET,
    Shape,
    VerificationRequest,
    canonical_json,
)

pytestmark = pytest.mark.gpu

L3_SHAPE = Shape(op="l3_provable", m=128, k=2048, n=128)


@pytest.fixture(scope="module")
def valid_context():
    backend = PearlBackend()
    job = backend.new_job(L3_SHAPE, key=b"\x51" * 32, target=EASIEST_TARGET)
    backend.prepare(job)
    l2 = backend.run_l2(job)
    assert l2.status == "ok", l2.detail
    assert l2.artifact is not None and l2.artifact.target_met is True
    l3 = backend.run_l3_prove(job, l2)
    assert l3.status == "ok", l3.detail
    request = backend.verification_request(job, l3)
    return backend, request


def _request_dict(request):
    return json.loads(canonical_json(request))


def test_valid_request_is_accepted(valid_context):
    backend, request = valid_context
    verdict = backend.verify(request)
    assert verdict.accepted is True, verdict.reason


def test_verifier_rejects_wrong_output(valid_context):
    backend, request = valid_context
    data = _request_dict(request)
    opened = data["artifact"]["opened_block"]
    row = opened["a_row_indices"][0]
    col = opened["b_column_indices"][0]
    data["artifact"]["output"][row][col] += 1
    verdict = backend.verify(VerificationRequest.from_dict(data))
    assert verdict.accepted is False
    assert verdict.reason


def test_verifier_rejects_tampered_merkle_opening(valid_context):
    backend, request = valid_context
    data = _request_dict(request)
    proof = data["artifact"]["proof"]
    raw = bytearray(base64.b64decode(proof["plain_proof_base64"]))
    # PlainProof dims occupy 32 bytes; leaf_data length and leaf length take
    # another 16 bytes, so byte 48 is inside the first 1024-byte Merkle leaf.
    raw[48] ^= 0x01
    proof["plain_proof_base64"] = base64.b64encode(bytes(raw)).decode("ascii")
    verdict = backend.verify(VerificationRequest.from_dict(data))
    assert verdict.accepted is False
    assert verdict.reason


def test_verifier_rejects_target_the_transcript_does_not_meet(valid_context):
    backend, request = valid_context
    data = _request_dict(request)
    transcript = bytes.fromhex(data["artifact"]["transcript"])
    pow_key = bytes.fromhex(data["public_inputs"]["commitment_a_hex"])
    transcript_hash = int.from_bytes(
        blake3.blake3(transcript, key=pow_key).digest(), "little"
    )
    if transcript_hash == 0:
        pytest.skip("random transcript hash was zero")
    data["public_inputs"]["target"] = transcript_hash - 1
    verdict = backend.verify(VerificationRequest.from_dict(data))
    assert verdict.accepted is False
    assert verdict.reason


def test_verifier_rejects_proof_for_a_different_job(valid_context):
    backend, request = valid_context
    data = _request_dict(request)
    other_job = backend.new_job(
        request.shape, key=b"\x52" * 32, target=EASIEST_TARGET
    )
    assert other_job.public_inputs != request.public_inputs
    data["public_inputs"] = copy.deepcopy(other_job.public_inputs)
    verdict = backend.verify(VerificationRequest.from_dict(data))
    assert verdict.accepted is False
    assert verdict.reason


@pytest.mark.parametrize("mutation", ["truncate", "modify"])
def test_verifier_rejects_truncated_or_modified_proof_bytes(valid_context, mutation):
    backend, request = valid_context
    data = _request_dict(request)
    proof = data["artifact"]["proof"]
    raw = bytearray(bytes.fromhex(proof["proof_data_hex"]))
    assert len(raw) > 22
    if mutation == "truncate":
        raw = raw[:-1]
    else:
        raw[22] ^= 0x01
    proof["proof_data_hex"] = bytes(raw).hex()
    proof["proof_bytes"] = len(bytes.fromhex(proof["public_data_hex"])) + len(raw)
    verdict = backend.verify(VerificationRequest.from_dict(data))
    assert verdict.accepted is False
    assert verdict.reason


def test_blocked_proof_generation_preserves_error_without_artifact(monkeypatch):
    backend = PearlBackend()
    shape = Shape(op="tiny_blocked", m=128, k=256, n=128)
    job = backend.new_job(shape, key=b"\x53" * 32, target=EASIEST_TARGET)
    backend.prepare(job)
    l2 = backend.run_l2(job)
    assert l2.status == "ok", l2.detail
    assert l2.artifact is not None and l2.artifact.target_met is True

    def unavailable(*args, **kwargs):
        raise RuntimeError("synthetic proof generator unavailable")

    monkeypatch.setattr(
        pearl_mining, "generate_proof_for_cert_version", unavailable
    )
    l3 = backend.run_l3_prove(job, l2)
    assert l3.status == "blocked"
    assert "synthetic proof generator unavailable" in l3.detail
    assert l3.artifact is None
