"""构建 TraceFormer 流式事件分类模型。"""

from traceformer.config import TraceFormerConfig

from .spatiotemporal_cone import TraceFormer

__all__ = ["TraceFormer", "build_model"]


def build_model(config: TraceFormerConfig) -> TraceFormer:
    # 在创建网络前校验锥窗口与输入尺寸。
    config.validate()
    return TraceFormer(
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
