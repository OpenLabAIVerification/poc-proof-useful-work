"""Pinned Pearl prover backend for cost-ladder stages L0 through L2.

The backend deliberately wraps Pearl's own implementations instead of
reimplementing them: ``pearl_gemm.gemm`` for the plain int8 kernel,
``miner_base.commitment_hash.CommitmentHasher`` and
``miner_base.matrix_merkle_tree.MatrixMerkleTree`` for commitments and tensor
hashing, ``miner_base.noise_generation.NoiseGenerator`` for noise factors, and
``miner_base.noisy_gemm.NoisyGemm.noisy_gemm`` for the full L2 path.
"""

from __future__ import annotations

import struct
import uuid
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal

import blake3
import pearl_gemm
import torch
from miner_base.commitment_hash import CommitmentHasher
from miner_base.matrix_merkle_tree import MatrixMerkleTree
from miner_base.noise_generation import NoiseGenerator
from miner_base.noisy_gemm import TRANSCRIPT_SIZE_U32, NoisyGemm

from .pearl_types import CommitmentHash, PearlMiningConfigurationFactory
from .records import EASIEST_TARGET, HARDEST_TARGET, Job, Shape

NOISE_RANGE = 128
NOISE_RANK = 128
HASH_TILE_H = 16
HASH_TILE_W = 16
MATMUL_TILE_H = 128
MATMUL_TILE_W = 128

ROWS_PATTERN = [0, 8]
COLS_PATTERN = [
    0,
    1,
    8,
    9,
    16,
    17,
    24,
    25,
    32,
    33,
    40,
    41,
    48,
    49,
    56,
    57,
    64,
    65,
    72,
    73,
    80,
    81,
    88,
    89,
    96,
    97,
    104,
    105,
    112,
    113,
    120,
    121,
    128,
    129,
    136,
    137,
    144,
    145,
    152,
    153,
    160,
    161,
    168,
    169,
    176,
    177,
    184,
    185,
    192,
    193,
    200,
    201,
    208,
    209,
    216,
    217,
    224,
    225,
    232,
    233,
    240,
    241,
    248,
    249,
]

_HEADER_BYTES = 80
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
        return cls._stream_bytes(key, _DOMAIN_HEADER, shape, _HEADER_BYTES)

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


__all__ = [
    "CommitArtifact",
    "GemmArtifact",
    "L2Artifact",
    "NoiseArtifact",
    "OpenedBlockArtifact",
    "PearlBackend",
    "StageResult",
    "TensorHashArtifact",
]
