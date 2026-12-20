"""精确锥内全量池化：前缀和共享求和，三摘要进行中心注意力。"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F

from traceformer.config import ConeWindowConfig

from .cone_transformer import ConeTransformerBlock


@dataclass(frozen=True)
class PrefixSample:
    indices: torch.Tensor
    coords: torch.Tensor
    flat_indices: torch.Tensor
    shape: tuple[int, int, int]
    corner_cache: dict[tuple, torch.Tensor] | None = field(default=None, compare=False, repr=False)
    count_cache: dict[tuple, torch.Tensor] | None = field(default=None, compare=False, repr=False)


def _rectangle_indices(
    sample: PrefixSample,
    window: ConeWindowConfig,
    start: int,
    end: int,
) -> torch.Tensor:
    """生成四角索引；越过时间边界时四角均置零，使求和贡献为零。"""
    key = (window.spatial_radius, window.time_horizon, start, end)
    if sample.corner_cache is not None and key in sample.corner_cache:
        return sample.corner_cache[key]
    times, height, width = sample.shape
    xyz = sample.coords[start:end]
    distance = torch.arange(1, window.time_horizon + 1, device=xyz.device)
    # 历史越远，允许的空间位移越大。
    radius = window.spatial_radius * distance // window.time_horizon
    time = xyz[:, 2:3] - distance
    valid = (time >= 0) & (time < times)
    time = time.clamp(0, times - 1)
    x0 = (xyz[:, 0:1] - radius).clamp(0, width)
    x1 = (xyz[:, 0:1] + radius + 1).clamp(0, width)
    y0 = (xyz[:, 1:2] - radius).clamp(0, height)
    y1 = (xyz[:, 1:2] + radius + 1).clamp(0, height)
    base = time * (height + 1) * (width + 1)
    corners = torch.stack(
        (
            base + y1 * (width + 1) + x1,
            base + y0 * (width + 1) + x1,
            base + y1 * (width + 1) + x0,
            base + y0 * (width + 1) + x0,
        ),
        dim=-1,
    )
    corners = torch.where(valid[..., None], corners, 0)
    if sample.corner_cache is not None:
        sample.corner_cache[key] = corners
    return corners


class _ConeSums(torch.autograd.Function):
    """固定几何下的线性区域求和；反向只分配一张前缀表梯度。"""

    @staticmethod
    def forward(ctx, features, sample, windows, chunk_size):
        times, height, width = sample.shape
        grid = features.new_zeros((times * height * width, features.shape[-1]))
        grid.index_add_(0, sample.flat_indices, features)
        integral = F.pad(
            grid.reshape(times, height, width, -1).cumsum(1).cumsum(2), (0, 0, 1, 0, 1, 0)
        ).flatten(0, 2)
        # 成员数只依赖本次前向的坐标与窗口，特征前缀和仍逐层计算。
        count_key = windows
        counts = None if sample.count_cache is None else sample.count_cache.get(count_key)
        occupied = None
        if counts is None:
            occupied = torch.zeros(times * height * width, device=features.device, dtype=torch.int64)
            occupied.index_add_(0, sample.flat_indices, torch.ones_like(sample.flat_indices))
            occupied = F.pad(
                occupied.reshape(times, height, width).cumsum(1).cumsum(2), (1, 0, 1, 0)
            ).flatten()
        total = features.new_zeros((len(features), len(windows), features.shape[-1]))
        if occupied is not None:
            counts = torch.zeros(total.shape[:2], dtype=torch.int64, device=features.device)
            signs = features.new_tensor([1, -1, -1, 1])
        for start in range(0, len(features), chunk_size):
            end = min(start + chunk_size, len(features))
            for index, window in enumerate(windows):
                corners = _rectangle_indices(sample, window, start, end)
                rectangle = (
                    integral[corners[..., 0]]
                    - integral[corners[..., 1]]
                    - integral[corners[..., 2]]
                    + integral[corners[..., 3]]
                )
                total[start:end, index] = rectangle.sum(1)
                if occupied is not None:
                    counts[start:end, index] = (occupied[corners] * signs.long()).sum((1, 2))
        if occupied is not None and sample.count_cache is not None:
            sample.count_cache[count_key] = counts
        ctx.sample, ctx.windows, ctx.chunk_size = sample, windows, chunk_size
        ctx.feature_dim = features.shape[-1]
        ctx.mark_non_differentiable(counts)
        return total, counts

    @staticmethod
    def backward(ctx, grad_total, _grad_counts):
        sample = ctx.sample
        times, height, width = sample.shape
        grad_integral = grad_total.new_zeros((times * (height + 1) * (width + 1), ctx.feature_dim))
        for start in range(0, len(sample.indices), ctx.chunk_size):
            end = min(start + ctx.chunk_size, len(sample.indices))
            for index, window in enumerate(ctx.windows):
                corners = _rectangle_indices(sample, window, start, end)
                grad = grad_total[start:end, index]
                grad = grad[:, None].expand(-1, corners.shape[1], -1).reshape(-1, ctx.feature_dim)
                for corner, sign in enumerate((1, -1, -1, 1)):
                    grad_integral.index_add_(0, corners[..., corner].reshape(-1), grad * sign)
        # 前缀和的伴随是逆向累加，再抽取输入 token 所在网格。
        grad_grid = grad_integral.reshape(times, height + 1, width + 1, -1)
        grad_grid = grad_grid.flip((1, 2)).cumsum(1).cumsum(2).flip((1, 2))
        grad_grid = grad_grid[:, 1:, 1:].reshape(-1, ctx.feature_dim)
        return grad_grid[sample.flat_indices], None, None, None


def prepare_prefix_geometry(coords: torch.Tensor, batches: torch.Tensor) -> list[PrefixSample]:
    """每次 encoder 前向只分组一次；不同样本不会共享前缀和。"""
    samples = []
    for batch in batches.unique():
        indices = torch.where(batches == batch)[0]
        xyz = coords[indices].long()
        # 平移后压缩网格范围，坐标差和锥边界保持不变。
        xyz = xyz - xyz.amin(dim=0)
        width, height, times = (xyz.amax(dim=0) + 1).tolist()
        flat = (xyz[:, 2] * height + xyz[:, 1]) * width + xyz[:, 0]
        # 整数几何仅在本次无梯度前向内复用；训练不保留索引缓存。
        cache = {} if not torch.is_grad_enabled() else None
        # CUDA 推理跨层复用锥计数，样本结束后随几何一起释放。
        count_cache = {} if cache is not None and coords.is_cuda else None
        samples.append(PrefixSample(indices, xyz, flat, (times, height, width), cache, count_cache))
    return samples


def prefix_cone_pool(
    values: torch.Tensor,
    weights: torch.Tensor,
    geometry: list[PrefixSample],
    windows: tuple[ConeWindowConfig, ...],
    chunk_size: int | None = None,
    *,
    precise: bool = False,
    min_weight_sum: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """返回 [N, 3, D] 摘要和 [N, 3] 成员数；不创建邻居列表。"""
    if chunk_size is None:
        # CUDA推理减少小分块发射；训练和CPU保留原临时内存规模。
        chunk_size = 16384 if values.is_cuda and not torch.is_grad_enabled() else 1024
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    summaries = values.new_zeros((len(values), len(windows), values.shape[-1]), dtype=torch.float32)
    counts = torch.zeros(summaries.shape[:2], dtype=torch.int64, device=values.device)
    for sample in geometry:
        selected = sample.indices
        w = weights[selected].float().reshape(-1, 1)
        features = torch.cat((values[selected].float() * w, w), dim=-1)
        if precise:
            # CPU 回放时用双精度积分，减少四角大数相减时的舍入误差。
            features = features.double()
        total, count = _ConeSums.apply(features, sample, windows, chunk_size)
        total = total.float()
        # 权重和不足下限时保留置信度，避免单个弱响应被归一化为满权。
        mean = total[..., :-1] / total[..., -1:].clamp_min(min_weight_sum)
        summaries[selected] = torch.where(count[..., None] > 0, mean, 0.0)
        counts[selected] = count
    return summaries, counts


class PrefixConeAttention(nn.Module):
    def __init__(
        self,
        token_dim: int,
        num_heads: int,
        windows: tuple[ConeWindowConfig, ...],
        dropout: float,
    ) -> None:
        super().__init__()
        self.windows = windows
        self.pool_value = nn.Linear(token_dim, token_dim)
        self.pool_weight = nn.Linear(token_dim, 1)
        self.shape_embedding = nn.Parameter(torch.empty(len(windows), token_dim))
        # 按发布版抽取两个方向的随机数，只注册过去方向。
        direction = torch.empty(2, token_dim)
        nn.init.normal_(self.shape_embedding, std=0.02)
        nn.init.normal_(direction, std=0.02)
        self.direction_embedding = nn.Parameter(direction[:1].clone())
        self.center_attention = nn.MultiheadAttention(token_dim, num_heads, dropout=dropout, batch_first=True)

    min_weight_sum = 1e-8

    @staticmethod
    def local_gate(logits):
        return logits.sigmoid() + 1e-4

    def forward(self, tokens, geometry, query=None):
        if not len(tokens):
            return tokens
        summaries, counts = prefix_cone_pool(
            self.pool_value(tokens),
            self.local_gate(self.pool_weight(tokens).float()),
            geometry,
            self.windows,
            min_weight_sum=self.min_weight_sum,
            precise=not tokens.is_cuda and not torch.is_grad_enabled(),
        )
        return self.fuse_summaries(tokens if query is None else query, summaries, counts)

    def fuse_summaries(self, tokens, summaries, counts):
        # 流式和整段计算共享三尺度注意力，空锥不参与归一化。
        embeddings = self.shape_embedding + self.direction_embedding
        summaries = summaries.to(tokens.dtype) + embeddings
        available = counts > 0
        valid = available.any(1)
        mask = ~available
        mask[~valid, 0] = False
        # CUDA带Dropout的高效注意力限制批量维度；按独立中心分批，不截断任何邻居。
        chunk_size = 32768 if tokens.is_cuda else len(tokens)
        chunks = []
        for start in range(0, len(tokens), chunk_size):
            end = min(start + chunk_size, len(tokens))
            context = summaries[start:end]
            chunk, _ = self.center_attention(
                tokens[start:end, None],
                context,
                context,
                key_padding_mask=mask[start:end],
                need_weights=False,
            )
            chunks.append(chunk[:, 0])
        output = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
        return torch.where(valid[:, None], output, 0.0)


class PrefixConeEncoder(nn.Module):
    def __init__(
        self,
        *,
        token_dim: int,
        num_heads: int,
        num_layers: int,
        windows: tuple[ConeWindowConfig, ...],
        mlp_ratio: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                ConeTransformerBlock(
                    token_dim=token_dim,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                    attention=PrefixConeAttention(token_dim, num_heads, windows, dropout),
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(token_dim)

    def forward(self, tokens, token_coords, token_batch_indices, *, query=None):
        geometry = prepare_prefix_geometry(token_coords, token_batch_indices)
        for layer in self.layers:
            tokens = layer(tokens, geometry, query if layer is self.layers[-1] else None)
        return self.final_norm(tokens)
