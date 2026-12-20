"""Complete sparse spatiotemporal-cone event detector."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from traceformer.config import CHECKPOINT_REFINEMENT, DEFAULT_CONE_WINDOWS, ConeWindowConfig

from .event_tokenizer import EventTokenizer
from .prefix_cone import PrefixConeEncoder


class ConeLinearDecoder(nn.Module):
    """空间锥为每个块生成一组局部分类权重和偏置。"""

    def __init__(self, token_dim, event_feature_dim):
        super().__init__()
        self.event_feature_dim = event_feature_dim
        self.projection = nn.Linear(token_dim, event_feature_dim + 1)

    def forward(self, token_features, event_token_indices, event_local_features):
        # 先按块投影再按事件展开，分类直接使用原始局部特征。
        params = self.projection(token_features)[event_token_indices]
        return (params[:, :-1] * event_local_features).sum(1) + params[:, -1]


def _skip_legacy_initialization(dim, context, scales):
    # 原版在最终分类层之前初始化过临时层。只推进随机流，保持训练起点一致。
    hidden = max(8, dim // 2)
    cell = max(8, context * 2)
    draws = (dim + 7) * dim + (dim + 1) * hidden + hidden + 1
    draws += (dim + 8) * context + scales * (5 * context + 3) * context
    draws += (context + 1 + context * (scales + 1) + 3) * cell + 2 * (cell + 1)
    torch.empty(draws).uniform_()


class TraceFormer(nn.Module):
    """TraceFormer 为每个原始事件预测目标 logit，保留既有权重键。"""

    output_names = (
        "event_logits",
        "base_event_logits",
        "event_refinement_cell_logits",
        "event_refinement_event_cell_indices",
        "event_refinement_event_logits",
        "token_features",
        "token_coords",
        "token_batch_indices",
        "event_token_indices",
    )

    def __init__(
        self,
        *,
        width: int,
        height: int,
        spatial_block_size_x: int,
        spatial_block_size_y: int,
        num_time_blocks: int,
        token_dim: int,
        event_embed_dim: int,
        num_layers: int,
        num_heads: int,
        mlp_ratio: float,
        dropout: float,
        num_pool_queries: int = 4,
        cone_windows: tuple[ConeWindowConfig, ...] = DEFAULT_CONE_WINDOWS,
    ) -> None:
        super().__init__()
        self.token_dim = int(token_dim)
        self.num_layers = int(num_layers)
        self.tokenizer = EventTokenizer(
            width=width,
            height=height,
            spatial_block_size_x=spatial_block_size_x,
            spatial_block_size_y=spatial_block_size_y,
            num_time_blocks=num_time_blocks,
            event_embed_dim=event_embed_dim,
            token_dim=token_dim,
            num_pool_queries=num_pool_queries,
        )
        self.encoder = PrefixConeEncoder(
            token_dim=token_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            windows=cone_windows,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )
        _skip_legacy_initialization(
            token_dim, CHECKPOINT_REFINEMENT["context_dim"], len(CHECKPOINT_REFINEMENT["scales"])
        )
        self.tokenizer.event_encoder[0] = nn.Linear(self.tokenizer.event_feature_dim, event_embed_dim)
        self.decoder = ConeLinearDecoder(token_dim, event_embed_dim)

    def forward(
        self,
        events: torch.Tensor,
        batch_indices: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        tokenized = self.tokenizer(events, batch_indices)
        features = self.encoder(
            tokenized.tokens, tokenized.token_coords, tokenized.token_batch_indices, query=tokenized.query
        )
        logits = self.decoder(features, tokenized.event_token_indices, tokenized.event_local_features)
        # 保留已发布的输出字段，兼容现有调用者。
        return {
            "event_logits": logits,
            "base_event_logits": logits,
            "event_refinement_cell_logits": logits.new_empty(0),
            "event_refinement_event_cell_indices": tokenized.event_token_indices[:0],
            "event_refinement_event_logits": torch.zeros_like(logits),
            "token_features": features,
            "token_coords": tokenized.token_coords,
            "token_batch_indices": tokenized.token_batch_indices,
            "event_token_indices": tokenized.event_token_indices,
        }
