"""Sparse event-to-block tokenization without a dense voxel volume."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

from .causal import causal_features


@dataclass(frozen=True)
class TokenizedEvents:
    tokens: torch.Tensor
    token_coords: torch.Tensor
    token_batch_indices: torch.Tensor
    event_token_indices: torch.Tensor
    event_local_features: torch.Tensor
    query: torch.Tensor | None = None


class EventTokenizer(nn.Module):
    """Map occupied regular spacetime blocks to learned tokens."""

    causal = True
    roll_limits = (25, 75, 175)
    stride = 3
    event_feature_dim = 8 + 3 * 9 * 2 + 3
    statistic_dim = 7

    def __init__(
        self,
        *,
        width: int,
        height: int,
        spatial_block_size_x: int,
        spatial_block_size_y: int,
        num_time_blocks: int,
        event_embed_dim: int,
        token_dim: int,
        num_pool_queries: int = 4,
    ) -> None:
        super().__init__()
        self.width = int(width)
        self.height = int(height)
        self.spatial_block_size_x = int(spatial_block_size_x)
        self.spatial_block_size_y = int(spatial_block_size_y)
        self.num_time_blocks = int(num_time_blocks)
        self.event_embed_dim = int(event_embed_dim)
        self.token_dim = int(token_dim)
        self.num_x_blocks = math.ceil(self.width / self.spatial_block_size_x)
        self.num_y_blocks = math.ceil(self.height / self.spatial_block_size_y)

        # 为复现种子 37 的初始化，按原顺序跳过旧池化层的随机数。
        dim = self.event_embed_dim
        torch.empty(7 * dim).uniform_()
        self.event_encoder = nn.Sequential(
            nn.Identity(),
            nn.LayerNorm(self.event_embed_dim),
            nn.GELU(),
            nn.Linear(self.event_embed_dim, self.event_embed_dim),
        )
        torch.empty(num_pool_queries, dim).normal_()
        torch.empty((3 + num_pool_queries) * dim**2 + 2 * dim).uniform_()
        self.position_encoder = nn.Sequential(
            nn.Linear(3, self.event_embed_dim),
            nn.GELU(),
        )
        projection_input = self.event_embed_dim * 2 + self.statistic_dim
        self.token_projection = nn.Sequential(
            nn.Linear(projection_input, self.token_dim),
            nn.LayerNorm(self.token_dim),
        )

    def _split_input(
        self,
        events: torch.Tensor,
        batch_indices: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if events.ndim != 2 or events.shape[1] != 4:
            raise ValueError("events must have shape [N,4]")
        if not events.is_floating_point():
            raise TypeError("events must have a floating dtype")
        parsed_batches = (
            torch.zeros(len(events), dtype=torch.long, device=events.device)
            if batch_indices is None
            else batch_indices.long()
        )
        if parsed_batches.ndim != 1 or len(parsed_batches) != len(events):
            raise ValueError("batch_indices must have shape [N]")
        if len(parsed_batches) and torch.any(parsed_batches < 0):
            raise ValueError("batch indices must be non-negative")
        return events, parsed_batches

    def _empty(self, events: torch.Tensor) -> TokenizedEvents:
        device = events.device
        dtype = events.dtype
        return TokenizedEvents(
            tokens=torch.empty((0, self.token_dim), dtype=dtype, device=device),
            token_coords=torch.empty((0, 3), dtype=torch.long, device=device),
            token_batch_indices=torch.empty((0,), dtype=torch.long, device=device),
            event_token_indices=torch.empty((0,), dtype=torch.long, device=device),
            event_local_features=torch.empty((0, self.event_embed_dim), dtype=dtype, device=device),
        )

    def _project_token(self, block_features, statistics, encoded_position):
        return self.token_projection(torch.cat((block_features, statistics, encoded_position), dim=1))

    def forward(
        self,
        events: torch.Tensor,
        batch_indices: torch.Tensor | None = None,
    ) -> TokenizedEvents:
        event_features, parsed_batches = self._split_input(events, batch_indices)
        if len(events) == 0:
            return self._empty(events)

        x, y, normalized_time, polarity = event_features.unbind(dim=1)
        x_index = torch.div(x.long(), self.spatial_block_size_x, rounding_mode="floor")
        y_index = torch.div(y.long(), self.spatial_block_size_y, rounding_mode="floor")
        scaled_time = normalized_time * self.num_time_blocks
        time_index = torch.clamp(scaled_time.long(), max=self.num_time_blocks - 1)
        local_features = causal_features(x, y, normalized_time, polarity, parsed_batches, self)
        cells_per_sample = self.num_x_blocks * self.num_y_blocks * self.num_time_blocks
        spatial_key = (time_index * self.num_y_blocks + y_index) * self.num_x_blocks + x_index
        composite_key = parsed_batches * cells_per_sample + spatial_key
        unique_keys, inverse, counts = torch.unique(
            composite_key,
            sorted=True,
            return_inverse=True,
            return_counts=True,
        )
        token_count = len(unique_keys)
        token_batches = torch.div(unique_keys, cells_per_sample, rounding_mode="floor")
        first = inverse.new_full((token_count,), len(events))
        first.scatter_reduce_(0, inverse, torch.arange(len(events), device=events.device), reduce="amin")
        statistics = local_features[first, :7]
        token_spatial_keys = unique_keys.remainder(cells_per_sample)
        token_time = torch.div(
            token_spatial_keys,
            self.num_x_blocks * self.num_y_blocks,
            rounding_mode="floor",
        )
        within_time = token_spatial_keys.remainder(self.num_x_blocks * self.num_y_blocks)
        token_y = torch.div(within_time, self.num_x_blocks, rounding_mode="floor")
        token_x = within_time.remainder(self.num_x_blocks)
        token_coords = torch.stack((token_x, token_y, token_time), dim=1)
        time_position = token_time.to(events.dtype) / max(1, self.num_time_blocks - 1)
        position = torch.stack(
            (
                token_x.to(events.dtype) / max(1, self.num_x_blocks - 1),
                token_y.to(events.dtype) / max(1, self.num_y_blocks - 1),
                time_position,
            ),
            dim=1,
        )
        encoded_position = self.position_encoder(position)

        # 首事件固定查询，块内均值只在后续时间步作为历史使用。
        local = self.event_encoder(local_features)
        query = self._project_token(local[first], statistics, encoded_position)
        block = local.new_zeros((token_count, self.event_embed_dim))
        block.index_add_(0, inverse, local)
        block = block / counts[:, None].to(local.dtype)
        stats = local.new_zeros((token_count, 7))
        stats.index_add_(0, inverse, local[:, :7])
        stats = stats / counts[:, None]
        stats[:, 0] = counts.float().log1p()
        tokens = self._project_token(block, stats, encoded_position)
        return TokenizedEvents(tokens, token_coords, token_batches, inverse, local, query)
