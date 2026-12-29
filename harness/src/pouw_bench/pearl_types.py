"""Gateway-free data types used by the selected Pearl miner-base modules.

These definitions mirror the pinned Pearl checkout at
``miner/pearl-gateway/src/pearl_gateway/comm/dataclasses.py`` and
``miner/pearl-gateway/src/pearl_gateway/comm/mining_configuration.py``.
Only the protocol values needed by the cost harness are included; no gateway
RPC, client, or loop code is copied.

Portions Copyright (c) 2025-2026 Pearl Research Labs, ISC licence: see
``LICENSES/ISC-Pearl.txt``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from pearl_mining import MiningConfiguration, MMAType, MoEConfig, PeriodicPattern


class PearlMiningConfigurationFactory:
    """Build a mining configuration from explicit row and column indices."""

    @classmethod
    def create(
        cls,
        common_dim: int,
        rank: int,
        row_indices: list[int],
        col_indices: list[int],
        moe: MoEConfig | None = None,
    ) -> MiningConfiguration:
        row_offset = min(row_indices)
        col_offset = min(col_indices)
        rows_pattern = PeriodicPattern.from_list([i - row_offset for i in row_indices])
        cols_pattern = PeriodicPattern.from_list([i - col_offset for i in col_indices])
        return MiningConfiguration(
            common_dim=common_dim,
            rank=rank,
            mma_type=MMAType.Int7xInt7ToInt32,
            rows_pattern=rows_pattern,
            cols_pattern=cols_pattern,
            moe=moe,
        )


@dataclass
class CommitmentHash:
    noise_seed_A: bytes
    noise_seed_B: bytes


@dataclass
class MoEBlockInfo:
    """MoE-specific data used when constructing a plain proof."""

    expert_index: int
    num_experts: int
    n_per_expert: int
    top_k: int
    inner_a_rows: list[int]
    inner_b_cols: list[int]
    routing_data: torch.Tensor
    expert_routing_offsets: list[int]


@dataclass
class OpenedBlockInfo:
    A_row_indices: list[int]
    B_column_indices: list[int]
    A: torch.Tensor | None
    B_t: torch.Tensor | None
    commitment_hash: CommitmentHash | None
    noise_rank: int
    moe: MoEBlockInfo | None = None
    noise_range: ClassVar[int] = 128

    def get_mining_config(self) -> MiningConfiguration:
        if self.A is None or self.B_t is None:
            raise ValueError("A and B must be provided")
        if self.moe is not None:
            return PearlMiningConfigurationFactory.create(
                common_dim=self.A.shape[1],
                rank=self.noise_rank,
                row_indices=self.moe.inner_a_rows,
                col_indices=self.moe.inner_b_cols,
                moe=MoEConfig(e=self.moe.num_experts, top_k=self.moe.top_k),
            )
        return PearlMiningConfigurationFactory.create(
            common_dim=self.A.shape[1],
            rank=self.noise_rank,
            row_indices=self.A_row_indices,
            col_indices=self.B_column_indices,
        )


@dataclass
class MiningJob:
    """Minimal job shape; the harness supplies its own headers and targets."""

    incomplete_header_bytes: bytes
    target: int
    cert_version: Any = None


__all__ = [
    "CommitmentHash",
    "MMAType",
    "MiningConfiguration",
    "MiningJob",
    "MoEBlockInfo",
    "MoEConfig",
    "OpenedBlockInfo",
    "PearlMiningConfigurationFactory",
    "PeriodicPattern",
]
