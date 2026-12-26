"""Pinned Pearl prover backend for cost-ladder stages L0 through L2.

The backend deliberately wraps Pearl's own implementations instead of
reimplementing them: ``pearl_gemm.gemm`` for the plain int8 kernel,
``miner_base.commitment_hash.CommitmentHasher`` and
``miner_base.matrix_merkle_tree.MatrixMerkleTree`` for commitments and tensor
hashing, ``miner_base.noise_generation.NoiseGenerator`` for noise factors, and
``miner_base.noisy_gemm.NoisyGemm.noisy_gemm`` for the full L2 path.
"""

from __future__ import annotations

import base64
import binascii
import copy
import struct
import time
import uuid
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

import blake3
import pearl_gemm
import pearl_mining
import torch
from miner_base.block_submission import create_proof
from miner_base.commitment_hash import CommitmentHasher
from miner_base.matrix_merkle_tree import MatrixMerkleTree
from miner_base.noise_generation import NoiseGenerator
from miner_base.noisy_gemm import TRANSCRIPT_SIZE_U32, NoisyGemm

from .pearl_types import CommitmentHash, OpenedBlockInfo, PearlMiningConfigurationFactory
from .records import (
    EASIEST_TARGET,
    HARDEST_TARGET,
    Job,
    Shape,
    VerificationRequest,
    Verdict,
)

NOISE_RANGE = 128
NOISE_RANK = 128
HASH_TILE_H = 16
HASH_TILE_W = 16
MATMUL_TILE_H = 128
MATMUL_TILE_W = 128

# The pinned NoisyGemm opens a contiguous hash_tile_h x hash_tile_w block,
# and OpenedBlockInfo.get_mining_config() derives the proof's periodic pattern
# from those indices. The job configuration must use the same normalized
# pattern or the proof's job_key will not match the commitment.
ROWS_PATTERN = list(range(HASH_TILE_H))
COLS_PATTERN = list(range(HASH_TILE_W))

_HEADER_BYTES = 76
_HEADER_SEED_BYTES = _HEADER_BYTES - 8
_HEADER_NBITS = 0x207FFFFF
_L3_CERT_VERSION = pearl_mining.CERT_VERSION_ZK_V3
_L3_CERT_VERSION_NAME = "CERT_VERSION_ZK_V3"
_L3_PROOF_MODE = "zk_v3_dense"
_DOMAIN_HEADER = "pouw_bench/header/v1"
_DOMAIN_OPERAND_A = "pouw_bench/operands/A/v1"
_DOMAIN_OPERAND_B = "pouw_bench/operands/B/v1"

# Runtime errors raised by Pearl's C++/CUDA validation checks are reported as
# unsupported shapes. Other runtime failures remain errors.
_VALIDATION_RUNTIME_MARKERS = (
    "must be divisible",
    "no gemm kernel found",
    "must be greater than",
    "must be in the range",
    "must be int8",
    "must fit",
    "tensor must have shape",
    "tensor must be in the range",
    "expected shapes are",
    "expected shape",
    "expected 32-byte",
    "invalid dtype",
    "invalid dtypes",
)


@dataclass
class StageResult:
    status: Literal["ok", "unsupported", "error", "blocked"]
    artifact: Any = None
    detail: str = ""
    substage_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class GemmArtifact:
    output: torch.Tensor
    kind: str
    context_only: bool = False


@dataclass
class CommitArtifact:
    noise_seed_a_hex: str
    noise_seed_b_hex: str


@dataclass
class TensorHashArtifact:
    a_root_hex: str
    b_root_hex: str


@dataclass
class NoiseArtifact:
    shapes: dict[str, list[int]]
    noise_rank: int
    noise_range: int


@dataclass
class OpenedBlockArtifact:
    a_row_indices: list[int]
    b_column_indices: list[int]
    noise_rank: int
    commitment_a_hex: str
    commitment_b_hex: str


@dataclass
class L2Artifact:
    output: torch.Tensor
    transcript: str
    transcript_tile: list[int]
    target_met: bool
    opened_block: OpenedBlockArtifact | None
    kind: str = "noisy_gemm"
    context_only: bool = False


@dataclass
class L3Artifact:
    output: torch.Tensor
    transcript: str
    transcript_tile: list[int]
    target_met: bool
    opened_block: OpenedBlockArtifact | None
    cert_version: int
    cert_version_name: str
    proof_mode: str
    public_data_hex: str
    proof_data_hex: str
    plain_proof_base64: str
    proof_bytes: int
    kind: str = "zk_proof"
    context_only: bool = False


class _VerificationError(ValueError):
    pass


@dataclass(frozen=True)
class _ParsedMerkleProof:
    leaf_data: list[bytes]
    leaf_indices: list[int]
    total_leaves: int
    root: bytes
    siblings: list[bytes]


@dataclass(frozen=True)
class _ParsedPlainProof:
    m: int
    n: int
    k: int
    noise_rank: int
    a_proof: _ParsedMerkleProof
    a_rows: list[int]
    bt_proof: _ParsedMerkleProof
    b_rows: list[int]


@dataclass
class _PreparedJob:
    job_id: str
    key: bytes
    target: int
    header: bytes
    mining_config: Any
    commitment: CommitmentHash
    a_cpu: torch.Tensor
    b_cpu: torch.Tensor
    a_dev: torch.Tensor | None
    b_nk_dev: torch.Tensor | None
    a_bf16_dev: torch.Tensor | None
    b_bf16_dev: torch.Tensor | None
    c_int8_buf: torch.Tensor | None
    a_scales: torch.Tensor | None
    b_scales: torch.Tensor | None
    noise: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
    noise_error: str | None


class _CapturingNoisyGemm(NoisyGemm):
    """NoisyGemm that records the transcripts the pinned method checks.

    Transcript construction and target checking remain entirely in the pinned
    base class; this wrapper only snapshots the already-built transcript buffers
    so the L2 artifact can expose them.
    """

    def __init__(self) -> None:
        super().__init__(
            noise_range=NOISE_RANGE,
            noise_rank=NOISE_RANK,
            hash_tile_h=HASH_TILE_H,
            hash_tile_w=HASH_TILE_W,
            matmul_tile_h=MATMUL_TILE_H,
            matmul_tile_w=MATMUL_TILE_W,
        )
        self.captured_transcripts: list[tuple[int, int, int, int, bytes]] = []
        self.hit_transcript: tuple[int, int, bytes] | None = None

    def _check_tile_transcripts(
        self,
        transcripts: list[list[Any]],
        i: int,
        j: int,
        pow_key: bytes,
        pow_target: int,
    ) -> bool:
        snapshot: list[tuple[int, int, bytes]] = []
        for hi, row in enumerate(transcripts):
            for wi, transcript in enumerate(row):
                raw = b"".join(struct.pack("<I", int(word)) for word in transcript.data)
                snapshot.append((hi, wi, raw))

        found = super()._check_tile_transcripts(transcripts, i, j, pow_key, pow_target)

        for hi, wi, raw in snapshot:
            self.captured_transcripts.append((i, j, hi, wi, raw))

        if found:
            info = self.get_opened_block_info()
            if info is not None:
                hi = (info.A_row_indices[0] - i) // self.hash_tile_h
                wi = (info.B_column_indices[0] - j) // self.hash_tile_w
                for tile_hi, tile_wi, raw in snapshot:
                    if (tile_hi, tile_wi) == (hi, wi):
                        row_start = i + tile_hi * self.hash_tile_h
                        col_start = j + tile_wi * self.hash_tile_w
                        self.hit_transcript = (row_start, col_start, raw)
                        break
        return found


def _is_validation_error(exc: BaseException) -> bool:
    if isinstance(exc, ValueError):
        return True
    if isinstance(exc, RuntimeError):
        message = str(exc).lower()
        return any(marker in message for marker in _VALIDATION_RUNTIME_MARKERS)
    return False


_PUBLIC_INPUT_KEYS = frozenset(
    {
        "key_hex",
        "target",
        "incomplete_header_hex",
        "commitment_a_hex",
        "commitment_b_hex",
        "noise_rank",
        "noise_range",
        "rows_pattern",
        "cols_pattern",
        "salted_dims",
        "transcript_size_u32",
    }
)
_ARTIFACT_KEYS = frozenset(
    {
        "output",
        "transcript",
        "transcript_tile",
        "target_met",
        "opened_block",
        "proof",
    }
)
_OPENED_BLOCK_KEYS = frozenset(
    {
        "a_row_indices",
        "b_column_indices",
        "noise_rank",
        "commitment_a_hex",
        "commitment_b_hex",
    }
)
_PROOF_KEYS = frozenset(
    {
        "cert_version",
        "cert_version_name",
        "proof_mode",
        "public_data_hex",
        "proof_data_hex",
        "plain_proof_base64",
        "proof_bytes",
    }
)
_INT32_MIN = -(1 << 31)
_INT32_MAX = (1 << 31) - 1


def _fail(message: str) -> None:
    raise _VerificationError(message)


def _short_reason(message: str, limit: int = 300) -> str:
    if len(message) <= limit:
        return message
    return f"{message[: limit - 3]}..."


def _require_int(
    value: Any,
    name: str,
    *,
    lo: int | None = None,
    hi: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(f"{name} must be an integer")
    if lo is not None and value < lo:
        _fail(f"{name} must be >= {lo}")
    if hi is not None and value > hi:
        _fail(f"{name} must be <= {hi}")
    return value


def _hex_bytes(value: Any, length: int, name: str) -> bytes:
    if not isinstance(value, str):
        _fail(f"{name} must be a hex string")
    if len(value) != 2 * length:
        _fail(f"{name} must be {length} bytes")
    try:
        raw = bytes.fromhex(value)
    except ValueError as exc:
        _fail(f"{name} is not valid hex: {exc}")
    if len(raw) != length:
        _fail(f"{name} must be {length} bytes")
    return raw


def _hex_bytes_any(value: Any, name: str) -> bytes:
    if not isinstance(value, str) or not value or len(value) % 2:
        _fail(f"{name} must be a non-empty even-length hex string")
    try:
        return bytes.fromhex(value)
    except ValueError as exc:
        _fail(f"{name} is not valid hex: {exc}")


def _pattern_list(value: Any, name: str) -> list[int]:
    if not isinstance(value, list) or not value:
        _fail(f"{name} must be a non-empty list")
    result: list[int] = []
    for item in value:
        result.append(_require_int(item, f"{name} entry", lo=0))
    if result[0] != 0:
        _fail(f"{name} must start at 0")
    if any(right <= left for left, right in zip(result, result[1:])):
        _fail(f"{name} must be strictly increasing")
    return result


def _row_indices(value: Any, name: str, limit: int) -> list[int]:
    if not isinstance(value, list) or not value:
        _fail(f"{name} must be a non-empty list")
    rows = [_require_int(item, f"{name} entry", lo=0) for item in value]
    if any(row >= limit for row in rows):
        _fail(f"{name} contains an index outside the matrix")
    if any(right <= left for left, right in zip(rows, rows[1:])):
        _fail(f"{name} must be strictly increasing")
    return rows


def _parse_plain_proof_base64(value: Any) -> _ParsedPlainProof:
    if not isinstance(value, str):
        _fail("proof.plain_proof_base64 must be a string")
    try:
        raw = base64.b64decode(value.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error, ValueError) as exc:
        _fail(f"plain proof base64 is invalid: {exc}")

    offset = 0

    def take(length: int, label: str) -> bytes:
        nonlocal offset
        if length < 0 or offset + length > len(raw):
            _fail(f"plain proof is truncated at {label}")
        chunk = raw[offset : offset + length]
        offset += length
        return chunk

    def read_u64(label: str) -> int:
        return int.from_bytes(take(8, label), "little")

    def read_vec_usize(label: str) -> list[int]:
        count = read_u64(f"{label}.len")
        if count > (len(raw) - offset) // 8:
            _fail(f"plain proof is truncated in {label}")
        return [read_u64(f"{label}[{index}]") for index in range(count)]

    def read_merkle(label: str) -> _ParsedMerkleProof:
        leaf_count = read_u64(f"{label}.leaf_data.len")
        if leaf_count == 0:
            _fail(f"{label}.leaf_data must not be empty")
        if leaf_count > (len(raw) - offset) // (8 + 1024):
            _fail(f"plain proof is truncated in {label}.leaf_data")
        leaf_data: list[bytes] = []
        for index in range(leaf_count):
            leaf_len = read_u64(f"{label}.leaf_data[{index}].len")
            if leaf_len != 1024:
                _fail(f"{label}.leaf_data[{index}] must be 1024 bytes")
            leaf_data.append(take(leaf_len, f"{label}.leaf_data[{index}]"))
        leaf_indices = read_vec_usize(f"{label}.leaf_indices")
        total_leaves = read_u64(f"{label}.total_leaves")
        root = take(32, f"{label}.root")
        sibling_count = read_u64(f"{label}.siblings.len")
        if sibling_count > (len(raw) - offset) // 32:
            _fail(f"plain proof is truncated in {label}.siblings")
        siblings = [
            take(32, f"{label}.siblings[{index}]")
            for index in range(sibling_count)
        ]
        return _ParsedMerkleProof(
            leaf_data=leaf_data,
            leaf_indices=leaf_indices,
            total_leaves=total_leaves,
            root=root,
            siblings=siblings,
        )

    m = read_u64("m")
    n = read_u64("n")
    k = read_u64("k")
    noise_rank = read_u64("noise_rank")
    a_proof = read_merkle("a.proof")
    a_rows = read_vec_usize("a.row_indices")
    bt_proof = read_merkle("bt.proof")
    b_rows = read_vec_usize("bt.row_indices")
    moe_tag = take(1, "moe")[0]
    if moe_tag == 1:
        _fail("MoE plain proofs are not supported by the dense harness")
    if moe_tag != 0:
        _fail(f"invalid plain proof moe option tag {moe_tag}")
    if offset != len(raw):
        _fail("plain proof has trailing bytes")
    return _ParsedPlainProof(
        m=m,
        n=n,
        k=k,
        noise_rank=noise_rank,
        a_proof=a_proof,
        a_rows=a_rows,
        bt_proof=bt_proof,
        b_rows=b_rows,
    )


def _expected_leaf_indices(rows: list[int], k: int) -> list[int]:
    indices: set[int] = set()
    for row in rows:
        first = (row * k) // 1024
        last = ((row + 1) * k - 1) // 1024
        indices.update(range(first, last + 1))
    return sorted(indices)


def _to_merkle_proof(parsed: _ParsedMerkleProof, label: str) -> Any:
    try:
        return pearl_mining.MerkleProof(
            leaf_data=parsed.leaf_data,
            leaf_indices=parsed.leaf_indices,
            root=parsed.root,
            siblings=parsed.siblings,
            total_leaves=parsed.total_leaves,
        )
    except Exception as exc:
        _fail(f"{label} Merkle proof is malformed: {exc}")


def _extract_strips(
    merkle: Any, rows: list[int], k: int, label: str
) -> list[list[int]]:
    strips: list[list[int]] = []
    for row in rows:
        try:
            raw = bytes(merkle.extract_bytes(row * k, k))
        except Exception as exc:
            _fail(f"{label} Merkle opening cannot decode row {row}: {exc}")
        if len(raw) != k:
            _fail(f"{label} Merkle opening returned {len(raw)} bytes for row {row}")
        values = [byte if byte < 128 else byte - 256 for byte in raw]
        if any(value < -64 or value > 64 for value in values):
            _fail(f"{label} Merkle opening row {row} is outside [-64, 64]")
        strips.append(values)
    return strips


def _verify_request(request: VerificationRequest) -> str:
    if not isinstance(request, VerificationRequest):
        _fail("request must be a VerificationRequest")
    shape = request.shape
    if shape.k > (1 << 16):
        _fail("shape k exceeds protocol limit")
    if shape.m > (1 << 24) or shape.n > (1 << 24):
        _fail("shape m/n exceeds protocol limit")

    public = request.public_inputs
    if not isinstance(public, dict):
        _fail("public_inputs must be an object")
    public_keys = set(public)
    if public_keys != _PUBLIC_INPUT_KEYS:
        missing = sorted(_PUBLIC_INPUT_KEYS - public_keys)
        extra = sorted(public_keys - _PUBLIC_INPUT_KEYS)
        if missing:
            _fail(f"public_inputs missing keys: {', '.join(missing)}")
        _fail(f"public_inputs has unexpected keys: {', '.join(extra)}")

    key = _hex_bytes(public["key_hex"], 32, "public_inputs.key_hex")
    target = _require_int(
        public["target"], "public_inputs.target", lo=HARDEST_TARGET, hi=EASIEST_TARGET
    )
    header_bytes = _hex_bytes(
        public["incomplete_header_hex"], _HEADER_BYTES, "public_inputs.incomplete_header_hex"
    )
    try:
        header = pearl_mining.IncompleteBlockHeader.from_bytes(header_bytes)
    except Exception as exc:
        _fail(f"invalid incomplete header: {exc}")
    if bytes(header.to_bytes()) != header_bytes:
        _fail("incomplete header is not canonically serialized")
    try:
        expected_header = PearlBackend._make_header(key, shape)
    except Exception as exc:
        _fail(f"could not derive job header: {exc}")
    if header_bytes != expected_header:
        _fail("incomplete header does not match job key and shape")

    commitment_a = _hex_bytes(
        public["commitment_a_hex"], 32, "public_inputs.commitment_a_hex"
    )
    commitment_b = _hex_bytes(
        public["commitment_b_hex"], 32, "public_inputs.commitment_b_hex"
    )
    noise_rank = _require_int(public["noise_rank"], "public_inputs.noise_rank", lo=1)
    noise_range = _require_int(
        public["noise_range"], "public_inputs.noise_range", lo=0, hi=128
    )
    if noise_range != NOISE_RANGE:
        _fail(f"unsupported noise_range {noise_range}")
    rows_pattern = _pattern_list(public["rows_pattern"], "public_inputs.rows_pattern")
    cols_pattern = _pattern_list(public["cols_pattern"], "public_inputs.cols_pattern")
    salted_dims = public["salted_dims"]
    if not isinstance(salted_dims, list) or len(salted_dims) != 2:
        _fail("public_inputs.salted_dims must be [m, n]")
    salted_m = _require_int(salted_dims[0], "public_inputs.salted_dims[0]", lo=1)
    salted_n = _require_int(salted_dims[1], "public_inputs.salted_dims[1]", lo=1)
    if (salted_m, salted_n) != (shape.m, shape.n):
        _fail("public_inputs.salted_dims do not match shape")
    transcript_size = _require_int(
        public["transcript_size_u32"], "public_inputs.transcript_size_u32", lo=1
    )
    if transcript_size != TRANSCRIPT_SIZE_U32:
        _fail("public_inputs.transcript_size_u32 does not match transcript format")

    try:
        expected_config = PearlMiningConfigurationFactory.create(
            common_dim=shape.k,
            rank=noise_rank,
            row_indices=rows_pattern,
            col_indices=cols_pattern,
        )
        expected_config_bytes = bytes(expected_config.to_bytes())
    except Exception as exc:
        _fail(f"invalid mining configuration: {exc}")

    artifact = request.artifact
    if not isinstance(artifact, dict):
        _fail("artifact must be an object")
    missing = sorted(_ARTIFACT_KEYS - set(artifact))
    if missing:
        _fail(f"artifact missing keys: {', '.join(missing)}")

    output = artifact["output"]
    if not isinstance(output, list) or len(output) != shape.m:
        _fail("artifact.output must have m rows")
    for row_index, row in enumerate(output):
        if not isinstance(row, list) or len(row) != shape.n:
            _fail(f"artifact.output row {row_index} must have n entries")
        for value in row:
            if isinstance(value, bool) or not isinstance(value, int):
                _fail("artifact.output entries must be integers")
            if value < _INT32_MIN or value > _INT32_MAX:
                _fail("artifact.output entry is outside int32 range")

    transcript = _hex_bytes(
        artifact["transcript"], 4 * TRANSCRIPT_SIZE_U32, "artifact.transcript"
    )
    transcript_tile = artifact["transcript_tile"]
    if not isinstance(transcript_tile, list) or len(transcript_tile) != 2:
        _fail("artifact.transcript_tile must be [row, column]")
    tile_row = _require_int(transcript_tile[0], "artifact.transcript_tile[0]", lo=0)
    tile_col = _require_int(transcript_tile[1], "artifact.transcript_tile[1]", lo=0)
    target_met = artifact["target_met"]
    if not isinstance(target_met, bool):
        _fail("artifact.target_met must be boolean")
    if not target_met:
        _fail("artifact did not report a met target")

    opened = artifact["opened_block"]
    if not isinstance(opened, dict):
        _fail("artifact.opened_block must be an object")
    missing = sorted(_OPENED_BLOCK_KEYS - set(opened))
    if missing:
        _fail(f"artifact.opened_block missing keys: {', '.join(missing)}")
    opened_a_rows = _row_indices(
        opened["a_row_indices"], "artifact.opened_block.a_row_indices", shape.m
    )
    opened_b_rows = _row_indices(
        opened["b_column_indices"], "artifact.opened_block.b_column_indices", shape.n
    )
    opened_rank = _require_int(
        opened["noise_rank"], "artifact.opened_block.noise_rank", lo=1
    )
    opened_commitment_a = _hex_bytes(
        opened["commitment_a_hex"], 32, "artifact.opened_block.commitment_a_hex"
    )
    opened_commitment_b = _hex_bytes(
        opened["commitment_b_hex"], 32, "artifact.opened_block.commitment_b_hex"
    )
    if opened_rank != noise_rank:
        _fail("opened block noise rank does not match public input")
    if opened_commitment_a != commitment_a or opened_commitment_b != commitment_b:
        _fail("opened block commitments do not match public inputs")

    proof = artifact["proof"]
    if not isinstance(proof, dict):
        _fail("artifact.proof must be an object")
    missing = sorted(_PROOF_KEYS - set(proof))
    if missing:
        _fail(f"artifact.proof missing keys: {', '.join(missing)}")
    cert_version = _require_int(
        proof["cert_version"], "artifact.proof.cert_version", lo=0
    )
    if cert_version != _L3_CERT_VERSION:
        _fail(f"unsupported certificate version {cert_version}")
    if proof["cert_version_name"] != _L3_CERT_VERSION_NAME:
        _fail("artifact.proof.cert_version_name does not match cert_version")
    if proof["proof_mode"] != _L3_PROOF_MODE:
        _fail("artifact.proof.proof_mode is not zk_v3_dense")
    public_data = _hex_bytes(
        proof["public_data_hex"],
        pearl_mining.PUBLICDATA_SIZE,
        "artifact.proof.public_data_hex",
    )
    proof_data = _hex_bytes_any(proof["proof_data_hex"], "artifact.proof.proof_data_hex")
    if len(proof_data) < 22:
        _fail("artifact.proof.proof_data_hex is too short")
    proof_bytes = _require_int(proof["proof_bytes"], "artifact.proof.proof_bytes", lo=1)
    if proof_bytes != len(public_data) + len(proof_data):
        _fail("artifact.proof.proof_bytes does not match proof bytes")
    plain_proof_base64 = proof["plain_proof_base64"]
    parsed_plain = _parse_plain_proof_base64(plain_proof_base64)

    if (
        parsed_plain.m != shape.m
        or parsed_plain.n != shape.n
        or parsed_plain.k != shape.k
    ):
        _fail("plain proof dimensions do not match shape")
    if parsed_plain.noise_rank != noise_rank:
        _fail("plain proof noise rank does not match public input")
    a_rows = _row_indices(parsed_plain.a_rows, "plain proof a.row_indices", shape.m)
    b_rows = _row_indices(parsed_plain.b_rows, "plain proof bt.row_indices", shape.n)
    if [row - a_rows[0] for row in a_rows] != rows_pattern:
        _fail("plain proof A row indices do not match public pattern")
    if [row - b_rows[0] for row in b_rows] != cols_pattern:
        _fail("plain proof B column indices do not match public pattern")
    if a_rows != opened_a_rows or b_rows != opened_b_rows:
        _fail("opened block indices do not match plain proof")

    config_bytes = public_data[0:52]
    hash_a = public_data[52:84]
    hash_b = public_data[84:116]
    hash_jackpot = public_data[116:148]
    m_pd, n_pd, t_rows, t_cols = struct.unpack_from("<IIII", public_data, 148)
    if (m_pd, n_pd) != (shape.m, shape.n):
        _fail("ZK public data dimensions do not match shape")
    if config_bytes != expected_config_bytes:
        _fail("ZK public data mining configuration does not match public inputs")
    if t_rows != a_rows[0] or t_cols != b_rows[0]:
        _fail("ZK public data offsets do not match plain proof rows")
    if (tile_row, tile_col) != (t_rows, t_cols):
        _fail("transcript tile does not match proven opening")
    if parsed_plain.a_proof.root != hash_a:
        _fail("A Merkle root does not match ZK public data")
    if parsed_plain.bt_proof.root != hash_b:
        _fail("B Merkle root does not match ZK public data")

    job_key = CommitmentHasher.get_key(header_bytes, expected_config)
    expected_a_leaves = (shape.m * shape.k + 1023) // 1024
    expected_b_leaves = (shape.n * shape.k + 1023) // 1024
    if parsed_plain.a_proof.total_leaves != expected_a_leaves:
        _fail("A Merkle tree leaf count does not match dimensions")
    if parsed_plain.bt_proof.total_leaves != expected_b_leaves:
        _fail("B Merkle tree leaf count does not match dimensions")
    if parsed_plain.a_proof.leaf_indices != _expected_leaf_indices(a_rows, shape.k):
        _fail("A Merkle opening leaf indices do not match opened rows")
    if parsed_plain.bt_proof.leaf_indices != _expected_leaf_indices(b_rows, shape.k):
        _fail("B Merkle opening leaf indices do not match opened rows")
    a_merkle = _to_merkle_proof(parsed_plain.a_proof, "A")
    bt_merkle = _to_merkle_proof(parsed_plain.bt_proof, "B")
    try:
        a_ok = bool(a_merkle.verify(job_key))
        b_ok = bool(bt_merkle.verify(job_key))
    except Exception as exc:
        _fail(f"Merkle opening verification failed: {exc}")
    if not a_ok:
        _fail("A Merkle opening does not match committed root")
    if not b_ok:
        _fail("B Merkle opening does not match committed root")

    commitment = CommitmentHasher.commitment_hash_from_merkle_roots(
        hash_a,
        hash_b,
        job_key,
        salted_dims=(shape.m, shape.n),
    )
    if commitment.noise_seed_A != commitment_a or commitment.noise_seed_B != commitment_b:
        _fail("public commitments do not match Merkle roots")

    transcript_hash = blake3.blake3(
        transcript, key=commitment.noise_seed_A
    ).digest()
    if transcript_hash != hash_jackpot:
        _fail("transcript hash does not match proven jackpot")
    if int.from_bytes(transcript_hash, "little") > target:
        _fail("transcript hash does not meet target")

    try:
        zk_proof = pearl_mining.ZKProof(public_data, proof_data)
        zk_ok, zk_message = pearl_mining.verify_proof_for_cert_version(
            cert_version, header, zk_proof
        )
    except Exception as exc:
        _fail(f"ZK proof deserialization/verification failed: {type(exc).__name__}: {exc}")
    if not bool(zk_ok):
        _fail(f"ZK proof rejected: {zk_message}")

    a_strips = _extract_strips(a_merkle, a_rows, shape.k, "A")
    b_strips = _extract_strips(bt_merkle, b_rows, shape.k, "B")
    for a_index, output_row in enumerate(a_rows):
        a_strip = a_strips[a_index]
        for b_index, output_col in enumerate(b_rows):
            expected = sum(
                left * right for left, right in zip(a_strip, b_strips[b_index])
            )
            if output[output_row][output_col] != expected:
                _fail("decoded output does not match proven opened tile")
    return "verified zk_v3_dense proof and opened output tile"


class PearlBackend:
    def __init__(self, *, device: str | torch.device | None = None) -> None:
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self._states: dict[str, _PreparedJob] = {}

    # ------------------------------------------------------------------
    # Job construction and preparation
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_key(key: Any) -> bytes:
        if not isinstance(key, (bytes, bytearray)) or len(key) != 32:
            raise ValueError("key must be 32 bytes")
        return bytes(key)

    @staticmethod
    def _validate_target(target: Any) -> int:
        if isinstance(target, bool) or not isinstance(target, int):
            raise ValueError("target must be an integer")
        if not (HARDEST_TARGET <= target <= EASIEST_TARGET):
            raise ValueError(
                f"target must be in [{HARDEST_TARGET}, {EASIEST_TARGET}], got {target}"
            )
        return target

    @staticmethod
    def _stream_bytes(key: bytes, domain: str, shape: Shape, length: int) -> bytes:
        op_bytes = shape.op.encode("utf-8")
        hasher = blake3.blake3(key=key)
        hasher.update(domain.encode("ascii"))
        hasher.update(struct.pack("<I", len(op_bytes)))
        hasher.update(op_bytes)
        hasher.update(struct.pack("<QQQ", shape.m, shape.k, shape.n))
        return hasher.digest(length=length)

    @classmethod
    def _make_header(cls, key: bytes, shape: Shape) -> bytes:
        raw = cls._stream_bytes(key, _DOMAIN_HEADER, shape, _HEADER_SEED_BYTES)
        header = pearl_mining.IncompleteBlockHeader(
            version=0,
            prev_block=raw[0:32],
            merkle_root=raw[32:64],
            timestamp=int.from_bytes(raw[64:68], "little"),
            nbits=_HEADER_NBITS,
        )
        return bytes(header.to_bytes())

    @classmethod
    def _make_operand(
        cls, key: bytes, domain: str, shape: Shape, rows: int, cols: int
    ) -> torch.Tensor:
        raw = cls._stream_bytes(key, domain, shape, rows * cols)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                bytes_tensor = torch.frombuffer(raw, dtype=torch.uint8)
        except (TypeError, ValueError):
            bytes_tensor = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        values = (bytes_tensor.to(torch.int16) % 3) - 1
        return values.to(torch.int8).reshape(rows, cols)

    @classmethod
    def _make_operands(cls, key: bytes, shape: Shape) -> tuple[torch.Tensor, torch.Tensor]:
        a = cls._make_operand(key, _DOMAIN_OPERAND_A, shape, shape.m, shape.k)
        b = cls._make_operand(key, _DOMAIN_OPERAND_B, shape, shape.k, shape.n)
        return a, b

    @staticmethod
    def _make_mining_config(shape: Shape, *, rows: list[int], cols: list[int], rank: int):
        return PearlMiningConfigurationFactory.create(
            common_dim=shape.k,
            rank=rank,
            row_indices=list(rows),
            col_indices=list(cols),
        )

    def new_job(self, shape: Shape, *, key: bytes, target: int) -> Job:
        if not isinstance(shape, Shape):
            raise TypeError("shape must be a Shape")
        key_bytes = self._validate_key(key)
        target_int = self._validate_target(target)
        header = self._make_header(key_bytes, shape)
        mining_config = self._make_mining_config(
            shape, rows=ROWS_PATTERN, cols=COLS_PATTERN, rank=NOISE_RANK
        )

        a, b = self._make_operands(key_bytes, shape)
        commitment = CommitmentHasher.commitment_hash(
            a,
            b,
            header,
            mining_config,
            salted_dims=(shape.m, shape.n),
        )
        del a, b

        public_inputs: dict[str, Any] = {
            "key_hex": key_bytes.hex(),
            "target": target_int,
            "incomplete_header_hex": header.hex(),
            "commitment_a_hex": commitment.noise_seed_A.hex(),
            "commitment_b_hex": commitment.noise_seed_B.hex(),
            "noise_rank": NOISE_RANK,
            "noise_range": NOISE_RANGE,
            "rows_pattern": list(ROWS_PATTERN),
            "cols_pattern": list(COLS_PATTERN),
            "salted_dims": [shape.m, shape.n],
            "transcript_size_u32": TRANSCRIPT_SIZE_U32,
        }
        return Job(
            job_id=str(uuid.uuid4()),
            shape=shape,
            public_inputs=public_inputs,
            expect_hit=False,
        )

    def prepare(self, job: Job) -> None:
        if not isinstance(job, Job):
            raise TypeError("job must be a Job")
        if job.job_id in self._states:
            return

        public = job.public_inputs
        try:
            key = bytes.fromhex(public["key_hex"])
            target = int(public["target"])
            header = bytes.fromhex(public["incomplete_header_hex"])
            commitment = CommitmentHash(
                noise_seed_A=bytes.fromhex(public["commitment_a_hex"]),
                noise_seed_B=bytes.fromhex(public["commitment_b_hex"]),
            )
            rank = int(public["noise_rank"])
            rows = list(public["rows_pattern"])
            cols = list(public["cols_pattern"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"job has invalid public_inputs: {exc}") from exc
        if len(key) != 32:
            raise ValueError("job public_inputs key_hex must decode to 32 bytes")
        self._validate_target(target)

        shape = job.shape
        mining_config = self._make_mining_config(shape, rows=rows, cols=cols, rank=rank)

        state: _PreparedJob | None = None
        try:
            a_cpu, b_cpu = self._make_operands(key, shape)

            try:
                noise = NoiseGenerator(
                    noise_rank=rank, noise_range=int(public["noise_range"])
                ).generate_noise_metrices(
                    commitment.noise_seed_A,
                    commitment.noise_seed_B,
                    shape.m,
                    shape.k,
                    shape.n,
                )
                noise_error = None
            except ValueError as exc:
                noise = None
                noise_error = f"{type(exc).__name__}: {exc}"

            if self.device.type != "cpu":
                a_dev = a_cpu.to(self.device)
                b_nk_dev = b_cpu.t().contiguous().to(self.device)
                a_bf16_dev = a_dev.to(torch.bfloat16)
                b_bf16_dev = b_cpu.to(self.device, dtype=torch.bfloat16)
                c_int8_buf = torch.empty(
                    (shape.m, shape.n), dtype=torch.bfloat16, device=self.device
                )
                a_scales = torch.ones((shape.m,), dtype=torch.float32, device=self.device)
                b_scales = torch.ones((shape.n,), dtype=torch.float32, device=self.device)
            else:
                a_dev = None
                b_nk_dev = None
                a_bf16_dev = a_cpu.to(torch.bfloat16)
                b_bf16_dev = b_cpu.to(torch.bfloat16)
                c_int8_buf = None
                a_scales = None
                b_scales = None

            state = _PreparedJob(
                job_id=job.job_id,
                key=key,
                target=target,
                header=header,
                mining_config=mining_config,
                commitment=commitment,
                a_cpu=a_cpu,
                b_cpu=b_cpu,
                a_dev=a_dev,
                b_nk_dev=b_nk_dev,
                a_bf16_dev=a_bf16_dev,
                b_bf16_dev=b_bf16_dev,
                c_int8_buf=c_int8_buf,
                a_scales=a_scales,
                b_scales=b_scales,
                noise=noise,
                noise_error=noise_error,
            )
            self._states[job.job_id] = state
        except Exception:
            state = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            raise

    def release(self, job_or_id: Job | str) -> None:
        job_id = job_or_id if isinstance(job_or_id, str) else job_or_id.job_id
        state = self._states.pop(job_id, None)
        del state
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _state(self, job: Job) -> _PreparedJob:
        state = self._states.get(job.job_id)
        if state is None:
            raise RuntimeError(f"job {job.job_id} has not been prepared")
        return state

    # ------------------------------------------------------------------
    # Reference product
    # ------------------------------------------------------------------
    def reference_output(self, job: Job) -> torch.Tensor:
        state = self._state(job)
        a_dev = state.a_dev if state.a_dev is not None else state.a_cpu
        b_dev = state.b_nk_dev if state.b_nk_dev is not None else state.b_cpu.t().contiguous()
        if a_dev.device.type != "cpu":
            try:
                return torch._int_mm(a_dev, b_dev.t())
            except (RuntimeError, NotImplementedError):
                result = torch.matmul(
                    state.a_cpu.to(torch.int32), state.b_cpu.to(torch.int32)
                )
                return result.to(a_dev.device)
        return torch.matmul(state.a_cpu.to(torch.int32), state.b_cpu.to(torch.int32))

    # ------------------------------------------------------------------
    # Stage execution
    # ------------------------------------------------------------------
    @staticmethod
    def _failure(exc: BaseException, context: str) -> StageResult:
        detail = f"{context}: {type(exc).__name__}: {exc}"
        status: Literal["unsupported", "error"] = (
            "unsupported" if _is_validation_error(exc) else "error"
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return StageResult(status=status, artifact=None, detail=detail)

    def run_l0_int8(self, job: Job) -> StageResult:
        try:
            state = self._state(job)
            if (
                state.a_dev is None
                or state.b_nk_dev is None
                or state.a_scales is None
                or state.b_scales is None
                or state.c_int8_buf is None
            ):
                raise RuntimeError("L0 int8 requires a CUDA device")
            pearl_gemm.gemm(
                state.a_dev,
                state.b_nk_dev,
                state.a_scales,
                state.b_scales,
                state.c_int8_buf,
            )
            return StageResult(
                status="ok",
                artifact=GemmArtifact(
                    output=state.c_int8_buf,
                    kind="int8",
                    context_only=False,
                ),
            )
        except Exception as exc:
            return self._failure(exc, "L0 int8")

    def run_l0_bf16(self, job: Job) -> StageResult:
        try:
            state = self._state(job)
            assert state.a_bf16_dev is not None and state.b_bf16_dev is not None
            output = torch.matmul(state.a_bf16_dev, state.b_bf16_dev)
            return StageResult(
                status="ok",
                artifact=GemmArtifact(
                    output=output,
                    kind="bf16",
                    context_only=True,
                ),
            )
        except Exception as exc:
            return self._failure(exc, "L0 bf16")

    def run_l1_commit(self, job: Job) -> StageResult:
        try:
            state = self._state(job)
            commitment = CommitmentHasher.commitment_hash(
                state.a_cpu,
                state.b_cpu,
                state.header,
                state.mining_config,
                salted_dims=(job.shape.m, job.shape.n),
            )
            return StageResult(
                status="ok",
                artifact=CommitArtifact(
                    noise_seed_a_hex=commitment.noise_seed_A.hex(),
                    noise_seed_b_hex=commitment.noise_seed_B.hex(),
                ),
            )
        except Exception as exc:
            return self._failure(exc, "L1 commit")

    def run_l1_tensor_hash(self, job: Job) -> StageResult:
        try:
            state = self._state(job)
            key = CommitmentHasher.get_key(state.header, state.mining_config)
            a_root = MatrixMerkleTree.tensor_hash(state.a_cpu, key)
            b_root = MatrixMerkleTree.tensor_hash(state.b_cpu.t(), key)
            return StageResult(
                status="ok",
                artifact=TensorHashArtifact(
                    a_root_hex=a_root.hex(),
                    b_root_hex=b_root.hex(),
                ),
            )
        except Exception as exc:
            return self._failure(exc, "L1 tensor hash")

    def run_l1_noise(self, job: Job) -> StageResult:
        try:
            state = self._state(job)
            noise_rank = int(job.public_inputs["noise_rank"])
            noise_range = int(job.public_inputs["noise_range"])
            generator = NoiseGenerator(noise_rank=noise_rank, noise_range=noise_range)
            e_al, e_ar, e_bl, e_br = generator.generate_noise_metrices(
                state.commitment.noise_seed_A,
                state.commitment.noise_seed_B,
                job.shape.m,
                job.shape.k,
                job.shape.n,
            )
            shapes = {
                "E_AL": list(e_al.shape),
                "E_AR": list(e_ar.shape),
                "E_BL": list(e_bl.shape),
                "E_BR": list(e_br.shape),
            }
            del e_al, e_ar, e_bl, e_br
            return StageResult(
                status="ok",
                artifact=NoiseArtifact(
                    shapes=shapes,
                    noise_rank=noise_rank,
                    noise_range=noise_range,
                ),
            )
        except Exception as exc:
            return self._failure(exc, "L1 noise")

    def run_l2(self, job: Job) -> StageResult:
        try:
            state = self._state(job)
            if state.noise is None:
                detail = state.noise_error or "noise generation is unavailable for this shape"
                return StageResult(status="unsupported", artifact=None, detail=detail)

            noisy_gemm = _CapturingNoisyGemm()
            output, found_block = noisy_gemm.noisy_gemm(
                state.a_cpu,
                state.b_cpu,
                *state.noise,
                state.commitment,
                pow_target=state.target,
            )

            if found_block and noisy_gemm.hit_transcript is not None:
                row_start, col_start, transcript_bytes = noisy_gemm.hit_transcript
            elif noisy_gemm.captured_transcripts:
                i, j, hi, wi, transcript_bytes = noisy_gemm.captured_transcripts[0]
                row_start = i + hi * HASH_TILE_H
                col_start = j + wi * HASH_TILE_W
            else:
                transcript_bytes = b"\x00" * (4 * TRANSCRIPT_SIZE_U32)
                row_start = col_start = 0

            opened_block: OpenedBlockArtifact | None = None
            if found_block:
                info = noisy_gemm.get_opened_block_info()
                if info is not None:
                    commitment = info.commitment_hash or state.commitment
                    opened_block = OpenedBlockArtifact(
                        a_row_indices=list(info.A_row_indices),
                        b_column_indices=list(info.B_column_indices),
                        noise_rank=info.noise_rank,
                        commitment_a_hex=commitment.noise_seed_A.hex(),
                        commitment_b_hex=commitment.noise_seed_B.hex(),
                    )

            output_on_device = output.to(self.device)
            return StageResult(
                status="ok",
                artifact=L2Artifact(
                    output=output_on_device,
                    transcript=transcript_bytes.hex(),
                    transcript_tile=[row_start, col_start],
                    target_met=bool(found_block),
                    opened_block=opened_block,
                ),
            )
        except Exception as exc:
            return self._failure(exc, "L2")

    # ------------------------------------------------------------------
    # L3 proof generation and standalone verification
    # ------------------------------------------------------------------
    def run_l3_prove(self, job: Job, l2_result: StageResult) -> StageResult:
        try:
            if (
                l2_result.status != "ok"
                or l2_result.artifact is None
                or not getattr(l2_result.artifact, "target_met", False)
                or getattr(l2_result.artifact, "opened_block", None) is None
            ):
                return StageResult(
                    status="blocked",
                    artifact=None,
                    detail="L3 prove requires a successful forced-hit L2 result",
                )
            state = self._state(job)
            l2_artifact = l2_result.artifact
            opened = l2_artifact.opened_block
            noise_rank = int(opened.noise_rank)

            info = OpenedBlockInfo(
                A_row_indices=list(opened.a_row_indices),
                B_column_indices=list(opened.b_column_indices),
                A=state.a_cpu,
                B_t=state.b_cpu.t().contiguous(),
                commitment_hash=state.commitment,
                noise_rank=noise_rank,
            )
            derived_config = info.get_mining_config()
            if bytes(derived_config.to_bytes()) != bytes(state.mining_config.to_bytes()):
                raise ValueError(
                    "opened-block mining config does not match committed job config"
                )

            header_obj = pearl_mining.IncompleteBlockHeader.from_bytes(state.header)
            started = time.perf_counter()
            plain_proof = create_proof(info, state.header)
            plain_proof_base64 = plain_proof.to_base64()
            plain_ms = (time.perf_counter() - started) * 1000.0

            started = time.perf_counter()
            zk_proof = pearl_mining.generate_proof_for_cert_version(
                _L3_CERT_VERSION, header_obj, plain_proof
            )
            public_data = bytes(zk_proof.public_data)
            proof_data = bytes(zk_proof.proof_data)
            zk_ms = (time.perf_counter() - started) * 1000.0
            if not public_data or not proof_data:
                raise RuntimeError("proof generator returned an empty proof")
            if len(public_data) != pearl_mining.PUBLICDATA_SIZE:
                raise RuntimeError(
                    f"proof generator returned {len(public_data)} public_data bytes"
                )

            artifact = L3Artifact(
                output=l2_artifact.output,
                transcript=l2_artifact.transcript,
                transcript_tile=list(l2_artifact.transcript_tile),
                target_met=bool(l2_artifact.target_met),
                opened_block=OpenedBlockArtifact(
                    a_row_indices=list(opened.a_row_indices),
                    b_column_indices=list(opened.b_column_indices),
                    noise_rank=noise_rank,
                    commitment_a_hex=opened.commitment_a_hex,
                    commitment_b_hex=opened.commitment_b_hex,
                ),
                cert_version=_L3_CERT_VERSION,
                cert_version_name=_L3_CERT_VERSION_NAME,
                proof_mode=_L3_PROOF_MODE,
                public_data_hex=public_data.hex(),
                proof_data_hex=proof_data.hex(),
                plain_proof_base64=plain_proof_base64,
                proof_bytes=len(public_data) + len(proof_data),
            )
            return StageResult(
                status="ok",
                artifact=artifact,
                substage_ms={"plain_proof": plain_ms, "zk_prove": zk_ms},
            )
        except Exception as exc:
            return StageResult(
                status="blocked",
                artifact=None,
                detail=f"L3 prove: {type(exc).__name__}: {exc}",
            )

    def verification_request(self, job: Job, l3_result: StageResult) -> VerificationRequest:
        if l3_result.status != "ok" or l3_result.artifact is None:
            raise ValueError("verification_request requires a successful L3 result")
        if not isinstance(job, Job):
            raise TypeError("job must be a Job")
        artifact = l3_result.artifact
        if not isinstance(artifact, L3Artifact):
            raise TypeError("L3 result artifact has an unexpected type")
        output = artifact.output.detach().cpu().to(torch.int32).tolist()
        opened = artifact.opened_block
        opened_dict = None
        if opened is not None:
            opened_dict = {
                "a_row_indices": list(opened.a_row_indices),
                "b_column_indices": list(opened.b_column_indices),
                "noise_rank": int(opened.noise_rank),
                "commitment_a_hex": opened.commitment_a_hex,
                "commitment_b_hex": opened.commitment_b_hex,
            }
        artifact_dict: dict[str, Any] = {
            "output": output,
            "transcript": artifact.transcript,
            "transcript_tile": list(artifact.transcript_tile),
            "target_met": bool(artifact.target_met),
            "opened_block": opened_dict,
            "proof": {
                "cert_version": int(artifact.cert_version),
                "cert_version_name": artifact.cert_version_name,
                "proof_mode": artifact.proof_mode,
                "public_data_hex": artifact.public_data_hex,
                "proof_data_hex": artifact.proof_data_hex,
                "plain_proof_base64": artifact.plain_proof_base64,
                "proof_bytes": int(artifact.proof_bytes),
            },
        }
        return VerificationRequest(
            shape=job.shape,
            public_inputs=copy.deepcopy(job.public_inputs),
            artifact=artifact_dict,
        )

    def verify(self, request: VerificationRequest) -> Verdict:
        try:
            reason = _verify_request(request)
            return Verdict(accepted=True, reason=reason)
        except _VerificationError as exc:
            return Verdict(accepted=False, reason=_short_reason(str(exc)))
        except Exception as exc:
            return Verdict(
                accepted=False,
                reason=_short_reason(
                    f"verification error: {type(exc).__name__}: {exc}"
                ),
            )


__all__ = [
    "CommitArtifact",
    "GemmArtifact",
    "L2Artifact",
    "L3Artifact",
    "NoiseArtifact",
    "OpenedBlockArtifact",
    "PearlBackend",
    "StageResult",
    "TensorHashArtifact",
]
