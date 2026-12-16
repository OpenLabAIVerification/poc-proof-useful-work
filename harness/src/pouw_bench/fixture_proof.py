"""Labelled fallback verification for Pearl's checked-in v2 ZK fixture."""

from __future__ import annotations

import time
from pathlib import Path

import pearl_mining

from .records import Verdict

# Parameters from zk-pow/src/v2/circuit/compat_test.rs::params().
FIXTURE_M = 6144
FIXTURE_N = 4096
FIXTURE_K = 2048
FIXTURE_RANK = 64
FIXTURE_CERT_VERSION = pearl_mining.CERT_VERSION_ZK_MOE
FIXTURE_PATH = (
    Path(__file__).resolve().parents[3]
    / ".pearl"
    / "src"
    / "zk-pow"
    / "src"
    / "v2"
    / "fixtures"
    / "v2_stark_proof.bin"
)
_FIXTURE_LABEL = (
    f"fixture v2_stark_proof.bin "
    f"(m={FIXTURE_M}, n={FIXTURE_N}, k={FIXTURE_K}, rank={FIXTURE_RANK})"
)


def verify_fixture() -> tuple[Verdict, int, float]:
    """Verify the pinned dense v2 fixture and return (verdict, bytes, ms)."""
    try:
        buffer = FIXTURE_PATH.read_bytes()
    except OSError as exc:
        return Verdict(False, f"{_FIXTURE_LABEL} unavailable: {exc}"), 0, 0.0

    public_data_len = int(pearl_mining.PUBLICDATA_SIZE)
    if len(buffer) <= public_data_len:
        return (
            Verdict(False, f"{_FIXTURE_LABEL} truncated: {len(buffer)} bytes"),
            len(buffer),
            0.0,
        )
    public_data = buffer[:public_data_len]
    proof_data = buffer[public_data_len:]

    header = pearl_mining.IncompleteBlockHeader(
        version=0,
        prev_block=b"\x01" * 32,
        merkle_root=b"\x02" * 32,
        timestamp=0x66666666,
        nbits=0x1D2FFFFF,
    )
    started = time.perf_counter()
    try:
        proof = pearl_mining.ZKProof(public_data, proof_data)
        ok, message = pearl_mining.verify_proof_for_cert_version(
            FIXTURE_CERT_VERSION, header, proof
        )
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return (
            Verdict(
                False,
                f"{_FIXTURE_LABEL} verification error: {type(exc).__name__}: {exc}",
            ),
            len(buffer),
            elapsed_ms,
        )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if ok:
        return Verdict(True, f"{_FIXTURE_LABEL}: {message}"), len(buffer), elapsed_ms
    return Verdict(False, f"{_FIXTURE_LABEL} rejected: {message}"), len(buffer), elapsed_ms


__all__ = [
    "FIXTURE_CERT_VERSION",
    "FIXTURE_K",
    "FIXTURE_M",
    "FIXTURE_N",
    "FIXTURE_PATH",
    "FIXTURE_RANK",
    "verify_fixture",
]
