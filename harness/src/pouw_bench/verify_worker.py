"""Standalone verifier worker: one VerificationRequest in, one VerifierResponse out."""

from __future__ import annotations

import json
import resource
import sys
import time
from typing import Any

from .pearl_backend import PearlBackend, _short_reason
from .records import VerificationRequest, Verdict, VerifierResponse, canonical_json


def _maxrss_bytes() -> int:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    # Linux reports ru_maxrss in KiB; macOS reports bytes.
    if sys.platform == "darwin":
        return int(usage.ru_maxrss)
    return int(usage.ru_maxrss) * 1024


def _response(
    verdict: Verdict, started_ns: int
) -> VerifierResponse:
    elapsed_ms = (time.perf_counter_ns() - started_ns) / 1_000_000.0
    return VerifierResponse(
        verdict=verdict,
        worker_verify_ms=elapsed_ms,
        maxrss_bytes=_maxrss_bytes(),
    )


def handle_payload(raw: bytes) -> VerifierResponse:
    started_ns = time.perf_counter_ns()
    try:
        data: Any = json.loads(raw.decode("utf-8"))
        request = VerificationRequest.from_dict(data)
    except Exception as exc:
        return _response(
            Verdict(
                accepted=False,
                reason=_short_reason(
                    f"invalid verification request: {type(exc).__name__}: {exc}"
                ),
            ),
            started_ns,
        )

    backend = PearlBackend(device="cpu")
    try:
        verdict = backend.verify(request)
    except Exception as exc:
        verdict = Verdict(
            accepted=False,
            reason=_short_reason(
                f"verifier error: {type(exc).__name__}: {exc}"
            ),
        )
    return _response(verdict, started_ns)


def main() -> int:
    raw = sys.stdin.buffer.read()
    response = handle_payload(raw)
    sys.stdout.write(canonical_json(response))
    sys.stdout.write("\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
