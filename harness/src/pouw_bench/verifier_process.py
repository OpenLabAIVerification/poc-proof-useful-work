"""Subprocess client for the standalone verifier worker."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence

from .records import (
    VerificationRequest,
    Verdict,
    VerifierResponse,
    canonical_json,
    verifier_response_from_dict,
)

DEFAULT_TIMEOUT_S = 300.0
MAX_DETAIL_CHARS = 2000


def _decode(data: bytes | str | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def _bound(text: str, limit: int = MAX_DETAIL_CHARS) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... [truncated {len(text) - limit} chars]"


def _detail(stdout: str, stderr: str) -> str:
    parts = []
    if stdout.strip():
        parts.append(f"stdout={stdout.strip()}")
    if stderr.strip():
        parts.append(f"stderr={stderr.strip()}")
    return "; ".join(parts)


def _rejected(reason: str) -> VerifierResponse:
    return VerifierResponse(
        verdict=Verdict(accepted=False, reason=_bound(reason)),
        worker_verify_ms=None,
        maxrss_bytes=None,
    )


def run_verifier(
    request: VerificationRequest,
    *,
    argv: Sequence[str] | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> VerifierResponse:
    """Run the verifier worker and convert every failure mode to rejection."""
    if argv is None:
        argv = [sys.executable, "-m", "pouw_bench.verify_worker"]
    try:
        payload = canonical_json(request).encode("utf-8")
    except (TypeError, ValueError) as exc:
        return _rejected(f"could not serialize verification request: {exc}")

    try:
        completed = subprocess.run(
            list(argv),
            input=payload,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = _decode(exc.stdout)
        stderr = _decode(exc.stderr)
        reason = f"verifier timeout after {timeout_s:g}s"
        detail = _detail(stdout, stderr)
        if detail:
            reason = f"{reason}: {detail}"
        return _rejected(reason)
    except OSError as exc:
        return _rejected(f"could not start verifier process: {exc}")

    stdout = _decode(completed.stdout)
    stderr = _decode(completed.stderr)

    if completed.returncode != 0:
        reason = f"verifier process exited with status {completed.returncode}"
        detail = _detail(stdout, stderr)
        if detail:
            reason = f"{reason}: {detail}"
        return _rejected(reason)

    try:
        data = json.loads(stdout)
    except (json.JSONDecodeError, ValueError) as exc:
        reason = f"verifier returned invalid JSON: {exc}"
        detail = _detail(stdout, stderr)
        if detail:
            reason = f"{reason}; {detail}"
        return _rejected(reason)

    try:
        return verifier_response_from_dict(data)
    except (TypeError, ValueError) as exc:
        reason = f"invalid verifier response schema: {exc}"
        detail = _detail(stdout, stderr)
        if detail:
            reason = f"{reason}; {detail}"
        return _rejected(reason)
