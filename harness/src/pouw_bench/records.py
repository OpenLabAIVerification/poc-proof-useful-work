"""JSON-safe records shared by the coordinator, backend, and verifier worker.

Only JSON values are allowed in records. Tensors, bytes, and other binary
objects must be encoded explicitly by the caller (for example as hex or lists)
before entering a record.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

HARDEST_TARGET = 0
EASIEST_TARGET = (1 << 256) - 1


def _to_jsonable(value: Any, *, path: str = "value") -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _to_jsonable(getattr(value, field.name), path=f"{path}.{field.name}")
            for field in fields(value)
        }
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path}: non-finite float is not a JSON value")
        return value
    if isinstance(value, list):
        return [_to_jsonable(item, path=f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"{path}: JSON object keys must be strings, got {type(key).__name__}"
                )
            result[key] = _to_jsonable(item, path=f"{path}.{key}")
        return result
    raise TypeError(f"{path}: not a JSON value: {type(value).__name__}")


def canonical_json(value: Any) -> str:
    """Return UTF-8 JSON with sorted keys and compact separators."""
    return json.dumps(
        _to_jsonable(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _require_json_object(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a JSON object, got {type(value).__name__}")
    # Validate every value now so invalid records fail at construction.
    _to_jsonable(value, path=name)
    return value


@dataclass(frozen=True)
class Shape:
    op: str
    m: int
    k: int
    n: int

    def __post_init__(self) -> None:
        if not isinstance(self.op, str) or not self.op:
            raise ValueError("shape op must be a non-empty string")
        for name in ("m", "k", "n"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"shape {name} must be a positive integer, got {value!r}")

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "m": self.m, "k": self.k, "n": self.n}

    @classmethod
    def from_dict(cls, data: Any) -> Shape:
        if not isinstance(data, dict):
            raise ValueError("shape must be a JSON object")
        try:
            return cls(
                op=data["op"],
                m=data["m"],
                k=data["k"],
                n=data["n"],
            )
        except KeyError as exc:
            raise ValueError(f"missing shape field: {exc.args[0]}") from exc


@dataclass(frozen=True)
class Job:
    job_id: str
    shape: Shape
    public_inputs: dict[str, Any]
    expect_hit: bool

    def __post_init__(self) -> None:
        if not isinstance(self.job_id, str) or not self.job_id:
            raise ValueError("job_id must be a non-empty string")
        if not isinstance(self.shape, Shape):
            raise TypeError("job shape must be a Shape")
        _require_json_object(self.public_inputs, name="public_inputs")
        if not isinstance(self.expect_hit, bool):
            raise TypeError("expect_hit must be a bool")

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "shape": self.shape,
            "public_inputs": self.public_inputs,
            "expect_hit": self.expect_hit,
        }

    @classmethod
    def from_dict(cls, data: Any) -> Job:
        if not isinstance(data, dict):
            raise ValueError("job must be a JSON object")
        try:
            return cls(
                job_id=data["job_id"],
                shape=Shape.from_dict(data["shape"]),
                public_inputs=data["public_inputs"],
                expect_hit=data["expect_hit"],
            )
        except KeyError as exc:
            raise ValueError(f"missing job field: {exc.args[0]}") from exc


@dataclass(frozen=True)
class VerificationRequest:
    shape: Shape
    public_inputs: dict[str, Any]
    artifact: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.shape, Shape):
            raise TypeError("request shape must be a Shape")
        _require_json_object(self.public_inputs, name="public_inputs")
        _require_json_object(self.artifact, name="artifact")

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": self.shape,
            "public_inputs": self.public_inputs,
            "artifact": self.artifact,
        }

    @classmethod
    def from_dict(cls, data: Any) -> VerificationRequest:
        if not isinstance(data, dict):
            raise ValueError("verification request must be a JSON object")
        try:
            return cls(
                shape=Shape.from_dict(data["shape"]),
                public_inputs=data["public_inputs"],
                artifact=data["artifact"],
            )
        except KeyError as exc:
            raise ValueError(f"missing verification request field: {exc.args[0]}") from exc


@dataclass(frozen=True)
class Verdict:
    accepted: bool
    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.accepted, bool):
            raise TypeError("verdict accepted must be a bool")
        if not isinstance(self.reason, str):
            raise TypeError("verdict reason must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {"accepted": self.accepted, "reason": self.reason}

    @classmethod
    def from_dict(cls, data: Any) -> Verdict:
        if not isinstance(data, dict):
            raise ValueError("verdict must be a JSON object")
        if "accepted" not in data:
            raise ValueError("missing verdict field: accepted")
        if "reason" not in data:
            raise ValueError("missing verdict field: reason")
        accepted = data["accepted"]
        reason = data["reason"]
        if not isinstance(accepted, bool):
            raise ValueError("verdict accepted must be a bool")
        if not isinstance(reason, str):
            raise ValueError("verdict reason must be a string")
        return cls(accepted=accepted, reason=reason)


def verifier_response_from_dict(data: Any) -> VerifierResponse:
    if not isinstance(data, dict):
        raise ValueError("verifier response must be a JSON object")
    if "verdict" not in data:
        raise ValueError("missing verifier response field: verdict")
    verdict = Verdict.from_dict(data["verdict"])

    worker_verify_ms = data.get("worker_verify_ms")
    if worker_verify_ms is not None:
        if (
            isinstance(worker_verify_ms, bool)
            or not isinstance(worker_verify_ms, (int, float))
            or not math.isfinite(worker_verify_ms)
            or worker_verify_ms < 0
        ):
            raise ValueError("worker_verify_ms must be a non-negative finite number or null")
        worker_verify_ms = float(worker_verify_ms)

    maxrss_bytes = data.get("maxrss_bytes")
    if maxrss_bytes is not None:
        if isinstance(maxrss_bytes, bool) or not isinstance(maxrss_bytes, int) or maxrss_bytes < 0:
            raise ValueError("maxrss_bytes must be a non-negative integer or null")

    return VerifierResponse(
        verdict=verdict,
        worker_verify_ms=worker_verify_ms,
        maxrss_bytes=maxrss_bytes,
    )


@dataclass(frozen=True)
class VerifierResponse:
    verdict: Verdict
    worker_verify_ms: float | None
    maxrss_bytes: int | None

    def __post_init__(self) -> None:
        if not isinstance(self.verdict, Verdict):
            raise TypeError("response verdict must be a Verdict")
        if self.worker_verify_ms is not None:
            if (
                isinstance(self.worker_verify_ms, bool)
                or not isinstance(self.worker_verify_ms, (int, float))
                or not math.isfinite(self.worker_verify_ms)
                or self.worker_verify_ms < 0
            ):
                raise ValueError("worker_verify_ms must be a non-negative finite number or null")
        if self.maxrss_bytes is not None:
            if (
                isinstance(self.maxrss_bytes, bool)
                or not isinstance(self.maxrss_bytes, int)
                or self.maxrss_bytes < 0
            ):
                raise ValueError("maxrss_bytes must be a non-negative integer or null")

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "worker_verify_ms": self.worker_verify_ms,
            "maxrss_bytes": self.maxrss_bytes,
        }

    @classmethod
    def from_dict(cls, data: Any) -> VerifierResponse:
        return verifier_response_from_dict(data)
