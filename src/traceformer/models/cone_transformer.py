"""历史摘要注意力与前馈残差更新。"""

import torch
from torch import nn


class ConeTransformerBlock(nn.Module):
    def __init__(
        self,
        *,
        token_dim: int,
        mlp_ratio: float,
        dropout: float,
        attention: nn.Module,
    ) -> None:
        super().__init__()
        hidden_dim = max(1, int(round(token_dim * mlp_ratio)))
        self.attention_norm = nn.LayerNorm(token_dim)
        self.attention = attention
        self.feed_forward_norm = nn.LayerNorm(token_dim)
        self.feed_forward = nn.Sequential(
            nn.Linear(token_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, token_dim),
        )
        self.residual_dropout = nn.Dropout(dropout)

    def forward(self, tokens, geometry, query=None):
        # 末层以首事件查询作为残差，防止同一块后续事件泄露。
        source = self.attention_norm(tokens)
        target = None if query is None else self.attention_norm(query)
        features = self.attention(source, geometry, target)
        return self.update(tokens if query is None else query, features)

    def update(self, tokens: torch.Tensor, attention_features: torch.Tensor) -> torch.Tensor:
        # 流式编码器先查询历史缓存，再沿用相同的残差和前馈更新。
        tokens = tokens + self.residual_dropout(attention_features)
        tokens = tokens + self.residual_dropout(self.feed_forward(self.feed_forward_norm(tokens)))
        return tokens
