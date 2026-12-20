"""模型基础模块，使用包级 build_model 按配置构建模型。"""

from .spatiotemporal_cone import TraceFormer

__all__ = ["TraceFormer"]
