"""Local coordinator: target/key selection and the verifier handoff."""

from __future__ import annotations

import secrets
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

from .records import (
    EASIEST_TARGET,
    HARDEST_TARGET,
    Job,
    Shape,
    VerificationRequest,
    VerifierResponse,
)


@dataclass
class StageResult:
    status: Literal["ok", "unsupported", "error", "blocked"]
    artifact: Any = None
    detail: str = ""
    substage_ms: dict[str, float] = field(default_factory=dict)


class ProverBackend(Protocol):
    def new_job(self, shape: Shape, *, key: bytes, target: int) -> Job: ...

    def verification_request(
        self, job: Job, artifact: dict[str, Any]
    ) -> VerificationRequest: ...


class Coordinator:
    def __init__(
        self,
        backend: ProverBackend,
        verify: Callable[[VerificationRequest], VerifierResponse],
    ) -> None:
        self._backend = backend
        self._verify = verify

    def new_job(
        self, shape: Shape, *, hit: bool, key: bytes | None = None
    ) -> Job:
        if key is None:
            key = secrets.token_bytes(32)
        target = EASIEST_TARGET if hit else HARDEST_TARGET
        backend_job = self._backend.new_job(shape, key=key, target=target)
        return replace(
            backend_job,
            job_id=str(uuid.uuid4()),
            expect_hit=hit,
        )

    def submit_hit(self, job: Job, artifact: dict[str, Any]) -> VerifierResponse:
        request = self._backend.verification_request(job, artifact)
        return self._verify(request)
