"""C101 构造与原始权重兼容性检查。"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from traceformer.config import CHECKPOINT_VARIANT, TraceFormerConfig
from traceformer.models import TraceFormer

# C101 的原始权重使用 C80 v6 标记。
VARIANTS = (CHECKPOINT_VARIANT,)


@dataclass(frozen=True)
class PaperSpec:
    variant: str = CHECKPOINT_VARIANT
    version: int = 6

    def __post_init__(self):
        if self.variant != CHECKPOINT_VARIANT or self.version != 6:
            raise ValueError("C101 requires C80 v6")

    def to_dict(self):
        return asdict(self)


def build_model(config: TraceFormerConfig, *, variant=None, ablation=None) -> TraceFormer:
    # 发布配置与权重必须对应同一个 C101 模型。
    config.validate()
    spec = ablation if ablation is not None else PaperSpec(variant or config.default_variant)
    if variant is not None and variant != spec.variant:
        raise ValueError("C101 requires C80 v6")
    model = TraceFormer(
        cone_windows=tuple(config.model.cone_windows),
        width=config.resolution.width,
        height=config.resolution.height,
        spatial_block_size_x=config.model.spatial_block_size_x,
        spatial_block_size_y=config.model.spatial_block_size_y,
        num_time_blocks=config.model.num_time_blocks,
        token_dim=config.model.token_dim,
        event_embed_dim=config.model.event_embed_dim,
        num_pool_queries=config.model.num_pool_queries,
        num_layers=config.model.num_layers,
        num_heads=config.model.num_heads,
        mlp_ratio=config.model.mlp_ratio,
        dropout=config.model.dropout,
    )
    model.ablation_spec = spec.to_dict()
    return model
