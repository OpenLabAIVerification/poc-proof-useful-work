import json

import pytest

from pouw_bench.records import (
    EASIEST_TARGET,
    HARDEST_TARGET,
    Shape,
    Verdict,
    VerificationRequest,
    VerifierResponse,
    canonical_json,
)


def test_target_constants():
    assert HARDEST_TARGET == 0
    assert EASIEST_TARGET == (1 << 256) - 1


@pytest.mark.parametrize("field", ["m", "k", "n"])
@pytest.mark.parametrize("bad", [0, -1])
def test_shape_rejects_non_positive_dimensions(field, bad):
    kwargs = {"op": "tiny", "m": 128, "k": 256, "n": 128}
    kwargs[field] = bad
    with pytest.raises(ValueError):
        Shape(**kwargs)


def test_shape_json_round_trip():
    shape = Shape(op="q_proj", m=1, k=5120, n=5120)
    text = canonical_json(shape)
    assert Shape.from_dict(json.loads(text)) == shape


def test_verification_request_json_round_trip():
    request = VerificationRequest(
        shape=Shape(op="tiny", m=128, k=256, n=128),
        public_inputs={
            "target": "0",
            "key_hex": "11" * 32,
            "nested": {"b": 1, "a": [True, None, "x"]},
        },
        artifact={"output": [[1, 2], [3, 4]], "proof": "00ff", "hit": True},
    )
    text = canonical_json(request)
    assert VerificationRequest.from_dict(json.loads(text)) == request


def test_verdict_json_round_trip():
    verdict = Verdict(accepted=False, reason="bad target")
    text = canonical_json(verdict)
    assert Verdict.from_dict(json.loads(text)) == verdict


def test_verifier_response_json_round_trip():
    response = VerifierResponse(
        verdict=Verdict(accepted=True, reason="ok"),
        worker_verify_ms=1.5,
        maxrss_bytes=4096,
    )
    text = canonical_json(response)
    assert VerifierResponse.from_dict(json.loads(text)) == response


def test_json_is_stable_across_key_orderings():
    shape = Shape(op="tiny", m=128, k=256, n=128)
    first = VerificationRequest(
        shape=shape,
        public_inputs={"z": 1, "a": {"y": 2, "x": 3}},
        artifact={"b": [1, 2], "a": True},
    )
    second = VerificationRequest(
        shape=shape,
        public_inputs={"a": {"x": 3, "y": 2}, "z": 1},
        artifact={"a": True, "b": [1, 2]},
    )
    assert canonical_json(first) == canonical_json(second)
    assert '"a":{"x":3,"y":2}' in canonical_json(first)
    assert ": " not in canonical_json(first)


def test_bytes_are_not_record_values():
    with pytest.raises((TypeError, ValueError)):
        canonical_json(
            VerificationRequest(
                shape=Shape(op="tiny", m=128, k=256, n=128),
                public_inputs={"key": b"\x11" * 32},
                artifact={},
            )
        )
