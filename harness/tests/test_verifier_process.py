import sys

from pouw_bench.records import (
    Shape,
    Verdict,
    VerificationRequest,
    VerifierResponse,
)
from pouw_bench.verifier_process import run_verifier


def make_request():
    return VerificationRequest(
        shape=Shape(op="tiny", m=128, k=256, n=128),
        public_inputs={"target": "0"},
        artifact={"output": [[1]]},
    )


def worker(code):
    return [sys.executable, "-c", code]


def test_valid_worker_json_is_accepted():
    code = (
        "import json, sys; "
        "request = json.load(sys.stdin); "
        "assert request['shape']['op'] == 'tiny'; "
        "print(json.dumps({"
        "'verdict': {'accepted': True, 'reason': 'ok'}, "
        "'worker_verify_ms': 1.25, "
        "'maxrss_bytes': 4096"
        "}))"
    )
    response = run_verifier(make_request(), argv=worker(code))
    assert response == VerifierResponse(
        verdict=Verdict(accepted=True, reason="ok"),
        worker_verify_ms=1.25,
        maxrss_bytes=4096,
    )


def test_optional_metrics_may_be_omitted():
    code = (
        "import json; "
        "print(json.dumps({'verdict': {'accepted': True, 'reason': 'ok'}}))"
    )
    response = run_verifier(make_request(), argv=worker(code))
    assert response.verdict == Verdict(accepted=True, reason="ok")
    assert response.worker_verify_ms is None
    assert response.maxrss_bytes is None


def test_nonzero_exit_is_rejected_with_bounded_detail():
    code = (
        "import sys; "
        "sys.stderr.write('boom ' + 'x' * 100000); "
        "sys.exit(2)"
    )
    response = run_verifier(make_request(), argv=worker(code))
    assert response.verdict.accepted is False
    assert "boom" in response.verdict.reason
    assert "2" in response.verdict.reason
    assert len(response.verdict.reason) < 5000
    assert response.worker_verify_ms is None
    assert response.maxrss_bytes is None


def test_malformed_json_is_rejected():
    response = run_verifier(make_request(), argv=worker("print('not json')"))
    assert response.verdict.accepted is False
    assert "not json" in response.verdict.reason or "JSON" in response.verdict.reason


def test_missing_verdict_field_is_rejected():
    code = "import json; print(json.dumps({'worker_verify_ms': 1.0}))"
    response = run_verifier(make_request(), argv=worker(code))
    assert response.verdict.accepted is False
    assert response.worker_verify_ms is None
    assert response.maxrss_bytes is None


def test_wrong_field_types_are_rejected():
    code = (
        "import json; "
        "print(json.dumps({'verdict': {'accepted': 'yes', 'reason': 'ok'}}))"
    )
    response = run_verifier(make_request(), argv=worker(code))
    assert response.verdict.accepted is False


def test_timeout_is_rejected():
    code = "import time; time.sleep(5)"
    response = run_verifier(make_request(), argv=worker(code), timeout_s=0.2)
    assert response.verdict.accepted is False
    assert "timeout" in response.verdict.reason.lower()
    assert response.worker_verify_ms is None
    assert response.maxrss_bytes is None


def test_request_is_valid_json_on_stdin():
    code = (
        "import json, sys; "
        "request = json.load(sys.stdin); "
        "assert request['artifact']['output'] == [[1]]; "
        "print(json.dumps({'verdict': {'accepted': True, 'reason': 'ok'}}))"
    )
    response = run_verifier(make_request(), argv=worker(code))
    assert response.verdict.accepted is True
