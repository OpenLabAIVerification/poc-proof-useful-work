import uuid

from pouw_bench.coordinator import Coordinator
from pouw_bench.records import (
    EASIEST_TARGET,
    HARDEST_TARGET,
    Job,
    Shape,
    Verdict,
    VerificationRequest,
    VerifierResponse,
    canonical_json,
)


class FakeBackend:
    def __init__(self):
        self.new_job_calls = []
        self.request_calls = []
        self.requests = []

    def new_job(self, shape, *, key, target):
        self.new_job_calls.append({"shape": shape, "key": key, "target": target})
        return Job(
            job_id="placeholder",
            shape=shape,
            public_inputs={"key_hex": key.hex(), "target": str(target)},
            expect_hit=False,
        )

    def verification_request(self, job, artifact):
        self.request_calls.append({"job": job, "artifact": artifact})
        request = VerificationRequest(
            shape=job.shape,
            public_inputs=dict(job.public_inputs),
            artifact=dict(artifact),
        )
        self.requests.append(request)
        return request


class FakeVerify:
    def __init__(self, response):
        self.response = response
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        return self.response


def test_miss_and_hit_targets_and_fresh_keys():
    backend = FakeBackend()
    coordinator = Coordinator(
        backend, FakeVerify(VerifierResponse(Verdict(True, "ok"), None, None))
    )
    shape = Shape(op="tiny", m=128, k=256, n=128)

    miss = coordinator.new_job(shape, hit=False)
    hit = coordinator.new_job(shape, hit=True)

    assert backend.new_job_calls[0]["target"] == HARDEST_TARGET == 0
    assert backend.new_job_calls[1]["target"] == EASIEST_TARGET == (1 << 256) - 1
    keys = [call["key"] for call in backend.new_job_calls]
    assert all(isinstance(key, bytes) and len(key) == 32 for key in keys)
    assert keys[0] != keys[1]
    assert miss.expect_hit is False and hit.expect_hit is True
    assert miss.shape == hit.shape == shape

    for job in (miss, hit):
        parsed = uuid.UUID(job.job_id)
        assert parsed.version == 4
    assert miss.job_id != hit.job_id


def test_supplied_key_is_passed_through_unchanged():
    backend = FakeBackend()
    coordinator = Coordinator(
        backend, FakeVerify(VerifierResponse(Verdict(True, "ok"), None, None))
    )
    key = b"\xab" * 32
    coordinator.new_job(Shape(op="tiny", m=128, k=256, n=128), hit=False, key=key)
    assert backend.new_job_calls[0]["key"] is key


def test_submit_hit_sends_backend_request_without_expect_hit():
    backend = FakeBackend()
    response = VerifierResponse(Verdict(accepted=True, reason="ok"), 0.5, 1024)
    verify = FakeVerify(response)
    coordinator = Coordinator(backend, verify)
    job = coordinator.new_job(Shape(op="tiny", m=128, k=256, n=128), hit=True)
    artifact = {"output": [[1, 2]], "transcript": "abcdef"}

    got = coordinator.submit_hit(job, artifact)

    assert got is response
    assert len(backend.requests) == 1
    assert verify.requests == [backend.requests[0]]
    assert verify.requests[0] == backend.requests[0]
    assert backend.request_calls[0]["artifact"] == artifact
    serialized = canonical_json(verify.requests[0])
    assert "expect_hit" not in serialized


def test_verifier_rejection_is_returned_unchanged():
    backend = FakeBackend()
    rejection = VerifierResponse(Verdict(accepted=False, reason="bad proof"), None, None)
    verify = FakeVerify(rejection)
    coordinator = Coordinator(backend, verify)
    job = coordinator.new_job(Shape(op="tiny", m=128, k=256, n=128), hit=True)

    got = coordinator.submit_hit(job, {"proof": "00"})

    assert got is rejection
    assert got.verdict.accepted is False
    assert got.verdict.reason == "bad proof"
