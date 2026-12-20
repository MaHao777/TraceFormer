"""Validated YAML configuration for the TraceFormer spatiotemporal cone model."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ResolutionConfig:
    width: int = 346
    height: int = 260


@dataclass(frozen=True)
class ConeWindowConfig:
    spatial_radius: int
    time_horizon: int


DEFAULT_CONE_WINDOWS = (
    ConeWindowConfig(8, 2),
    ConeWindowConfig(4, 4),
    ConeWindowConfig(2, 8),
)
# 发布编号与历史权重中的结构编号分开，原始 checkpoint 无需改写。
CHECKPOINT_VARIANT = "C80"
DEFAULT_CONFIG = Path("configs/c101.yaml")


@dataclass(frozen=True)
class ModelConfig:
    architecture: str = "prefix_cone"
    cone_windows: tuple[ConeWindowConfig, ...] = DEFAULT_CONE_WINDOWS
    spatial_block_size_x: int = 8
    spatial_block_size_y: int = 8
    num_time_blocks: int = 64
    token_dim: int = 64
    event_embed_dim: int = 64
    num_pool_queries: int = 4
    num_layers: int = 3
    num_heads: int = 4
    mlp_ratio: float = 2.0
    dropout: float = 0.1


@dataclass(frozen=True)
class InferenceConfig:
    sigmoid_threshold: float = 0.5


@dataclass(frozen=True)
class DatasetConfig:
    root: str | Path = "../训练集、验证集"
    duration_ms: float = 8000.0


@dataclass(frozen=True)
class TrainingConfig:
    stage: str = "full"
    device: str = "cpu"
    epochs: int = 3
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    seed: int = 37
    background_ratio: int = 10
    hard_negative_fraction: float = 0.0
    # 训练时围绕随机时刻伸缩时间轴，默认不启用。
    time_scale_range: float = 0.0
    scene_mix_probability: float = 0.0
    max_background_without_positive: int = 4096
    dense_sequence_event_threshold: int = 300000
    dense_sequence_background_polarity_max: float = 0.65
    dense_sequence_weight: float = 1.0
    min_learning_rate_ratio: float = 1.0
    lr_schedule: str = "legacy_cosine"
    save_training_state_interval: int = 0
    num_threads: int = 14
    output_root: str | Path = "outputs"
    gradient_clip_norm: float = 1.0
    mixed_precision: bool = False
    max_train_files: int | None = None
    max_val_files: int | None = None


@dataclass(frozen=True)
class LossConfig:
    focal_alpha: float = 0.75
    focal_gamma: float = 2.0
    lambda_dice: float = 1.0
    lambda_object_frame: float = 0.0
    object_frame_logit_margin: float = 2.0
    lambda_false_alarm: float = 0.0
    false_alarm_logit_margin: float = 0.0
    false_alarm_topk_per_frame: int = 32
    remote_negative_weight: float = 1.0


# 发布权重记录的初始化元数据，只用于校验权重和恢复旧断点。
CHECKPOINT_REFINEMENT = {
    "context_dim": 16,
    "scales": [
        {"spatial_block_size_x": size, "spatial_block_size_y": size, "frame_ms": ms}
        for size, ms in ((2, 10.0), (4, 25.0), (8, 50.0))
    ],
    "loss_weight": 0.2,
}


@dataclass(frozen=True)
class EvaluationConfig:
    optimize_threshold: bool = True
    threshold_steps: int = 19
    frame_ms: float = 50.0
    object_correct_fraction: float = 0.0001


def _positive_integer(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive non-boolean integer")


def _finite_real(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite non-boolean real value")
    return float(value)


def _path_value(value: object, name: str) -> None:
    if not isinstance(value, (str, Path)):
        raise ValueError(f"{name} must be a non-empty string or path")
    if not str(value).strip():
        raise ValueError(f"{name} must be a non-empty string or path")


@dataclass(frozen=True)
class TraceFormerConfig:
    resolution: ResolutionConfig = ResolutionConfig()
    model: ModelConfig = ModelConfig()
    inference: InferenceConfig = InferenceConfig()
    dataset: DatasetConfig = DatasetConfig()
    training: TrainingConfig = TrainingConfig()
    loss: LossConfig = LossConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    profile: str = "C101"

    @classmethod
    def default(cls) -> "TraceFormerConfig":
        return load_config()

    @property
    def default_variant(self) -> str:
        return CHECKPOINT_VARIANT

    @property
    def default_checkpoint(self) -> Path:
        return Path("weights/c101.pt")

    def validate(self) -> "TraceFormerConfig":
        if self.profile != "C101" or self.model.architecture != "prefix_cone":
            raise ValueError("C101 requires prefix_cone")
        _positive_integer(self.resolution.width, "resolution width")
        _positive_integer(self.resolution.height, "resolution height")
        for name in ("token_dim", "num_layers", "num_heads"):
            _positive_integer(getattr(self.model, name), f"model {name}")
        if self.model.token_dim % self.model.num_heads:
            raise ValueError("token_dim must be divisible by num_heads")
        if _finite_real(self.model.mlp_ratio, "mlp_ratio") <= 0:
            raise ValueError("mlp_ratio must be positive")
        dropout = _finite_real(self.model.dropout, "dropout")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        for name in (
            "spatial_block_size_x",
            "spatial_block_size_y",
            "num_time_blocks",
            "event_embed_dim",
            "num_pool_queries",
        ):
            _positive_integer(getattr(self.model, name), f"model {name}")
        if not isinstance(self.model.cone_windows, (tuple, list)) or len(self.model.cone_windows) != 3:
            raise ValueError("cone_windows must contain exactly three windows")
        for window in self.model.cone_windows:
            if not isinstance(window, ConeWindowConfig):
                raise ValueError("cone_windows must contain ConeWindowConfig values")
            _positive_integer(window.spatial_radius, "spatial_radius")
            _positive_integer(window.time_horizon, "time_horizon")
        threshold = _finite_real(self.inference.sigmoid_threshold, "sigmoid_threshold")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("sigmoid_threshold must be in [0, 1]")
        _path_value(self.dataset.root, "dataset root")
        if _finite_real(self.dataset.duration_ms, "duration_ms") <= 0:
            raise ValueError("duration_ms must be positive")
        if self.training.stage != "full":
            raise ValueError("C101 requires full training")
        if self.training.device not in {"cpu", "cuda"}:
            raise ValueError("training device must be 'cpu' or 'cuda'")
        _positive_integer(self.training.epochs, "epochs")
        if _finite_real(self.training.learning_rate, "learning_rate") <= 0:
            raise ValueError("learning_rate must be positive")
        if _finite_real(self.training.weight_decay, "weight_decay") < 0:
            raise ValueError("weight_decay must be non-negative")
        if isinstance(self.training.seed, bool) or not isinstance(self.training.seed, Integral):
            raise ValueError("seed must be an integer")
        if (
            isinstance(self.training.background_ratio, bool)
            or not isinstance(self.training.background_ratio, Integral)
            or self.training.background_ratio < 0
        ):
            raise ValueError("background_ratio must be a non-negative integer")
        hard_negative_fraction = _finite_real(
            self.training.hard_negative_fraction,
            "hard_negative_fraction",
        )
        if not 0 <= hard_negative_fraction <= 1:
            raise ValueError("hard_negative_fraction must be in [0,1]")
        _positive_integer(
            self.training.max_background_without_positive,
            "max_background_without_positive",
        )
        _positive_integer(
            self.training.dense_sequence_event_threshold,
            "dense_sequence_event_threshold",
        )
        polarity_max = _finite_real(
            self.training.dense_sequence_background_polarity_max,
            "dense_sequence_background_polarity_max",
        )
        if not 0.5 <= polarity_max <= 1:
            raise ValueError("dense_sequence_background_polarity_max must be in [0.5,1]")
        if (
            _finite_real(
                self.training.dense_sequence_weight,
                "dense_sequence_weight",
            )
            < 1
        ):
            raise ValueError("dense_sequence_weight must be at least 1")
        minimum_lr_ratio = _finite_real(
            self.training.min_learning_rate_ratio,
            "min_learning_rate_ratio",
        )
        if not 0 <= minimum_lr_ratio <= 1:
            raise ValueError("min_learning_rate_ratio must be in [0,1]")
        if self.training.lr_schedule != "legacy_cosine":
            raise ValueError("C101 requires legacy_cosine")
        state_interval = self.training.save_training_state_interval
        if isinstance(state_interval, bool) or not isinstance(state_interval, Integral) or state_interval < 0:
            raise ValueError("save_training_state_interval must be non-negative")
        _positive_integer(self.training.num_threads, "num_threads")
        if not 0 <= self.training.time_scale_range < 1:
            raise ValueError("time_scale_range must be in [0, 1)")
        if not 0 <= self.training.scene_mix_probability <= 1:
            raise ValueError("scene_mix_probability must be in [0, 1]")
        _path_value(self.training.output_root, "output_root")
        if _finite_real(self.training.gradient_clip_norm, "gradient_clip_norm") <= 0:
            raise ValueError("gradient_clip_norm must be positive")
        if self.training.mixed_precision is not False:
            raise ValueError("C101 requires FP32 training")
        for name in ("max_train_files", "max_val_files"):
            value = getattr(self.training, name)
            if value is not None:
                _positive_integer(value, name)
        alpha = _finite_real(self.loss.focal_alpha, "loss focal_alpha")
        if not 0 <= alpha <= 1:
            raise ValueError("loss focal_alpha must be in [0,1]")
        for name in (
            "focal_gamma",
            "lambda_object_frame",
            "lambda_false_alarm",
        ):
            if _finite_real(getattr(self.loss, name), f"loss {name}") < 0:
                raise ValueError(f"loss {name} must be non-negative")
        if _finite_real(self.loss.lambda_dice, "loss lambda_dice") <= 0:
            raise ValueError("loss lambda_dice must be positive")
        if _finite_real(self.loss.remote_negative_weight, "remote_negative_weight") != 1:
            raise ValueError("C101 requires remote_negative_weight = 1")
        _positive_integer(
            self.loss.false_alarm_topk_per_frame,
            "loss false_alarm_topk_per_frame",
        )
        _finite_real(
            self.loss.object_frame_logit_margin,
            "loss object_frame_logit_margin",
        )
        _finite_real(
            self.loss.false_alarm_logit_margin,
            "loss false_alarm_logit_margin",
        )
        if not isinstance(self.evaluation.optimize_threshold, bool):
            raise ValueError("optimize_threshold must be boolean")
        _positive_integer(self.evaluation.threshold_steps, "threshold_steps")
        if _finite_real(self.evaluation.frame_ms, "frame_ms") <= 0:
            raise ValueError("frame_ms must be positive")
        fraction = _finite_real(self.evaluation.object_correct_fraction, "object_correct_fraction")
        if not 0 <= fraction <= 1:
            raise ValueError("object_correct_fraction must be in [0,1]")
        return self

    def with_overrides(self, **values: Any) -> "TraceFormerConfig":
        supported = {"width", "height", "sigmoid_threshold"}
        unknown = set(values) - supported
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ValueError(f"unknown configuration override(s): {names}")
        resolution = replace(
            self.resolution, **{key: values[key] for key in ("width", "height") if key in values}
        )
        inference = replace(
            self.inference, **{key: values[key] for key in ("sigmoid_threshold",) if key in values}
        )
        return replace(self, resolution=resolution, inference=inference).validate()


def normalize_training_config(values):
    # 兼容旧 C101 运行目录的配置和断点，仅忽略未启用的实验选项。
    defaults = {
        "spatial_jitter": False,
        "spatial_flip": False,
        "time_jitter_ms": 0,
        "history_loss_weight": 0,
        "reverse_probability": 0,
        "reverse_tracks_only": False,
        "max_event_drop": 0,
        "clean_epochs": 0,
        "negative_cell_size": 0,
        "dense_swap_probability": 0,
        "trajectory_shift_probability": 0,
        "fast_learning_epochs": 0,
        "fixed_learning_rate_ratio": 0.2,
        "plateau_factor": 0.5,
        "plateau_patience": 2,
        "plateau_min_delta": 0.001,
        "mixed_precision_dtype": "float16",
    }
    return {k: v for k, v in values.items() if k not in defaults or v != defaults[k]}


def load_config(path: Path | str = DEFAULT_CONFIG) -> TraceFormerConfig:
    """Load YAML and resolve data/output paths relative to the configuration file."""
    config_path = Path(path).resolve()
    try:
        with config_path.open("r", encoding="utf-8") as stream:
            raw = yaml.safe_load(stream)
    except yaml.YAMLError as error:
        raise ValueError(f"invalid YAML configuration: {error}") from error
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("configuration must be a YAML mapping")
    allowed_sections = {
        "profile",
        "resolution",
        "model",
        "inference",
        "dataset",
        "training",
        "loss",
        "frame_refinement",
        "evaluation",
    }
    unknown_sections = set(raw) - allowed_sections
    if unknown_sections:
        names = ", ".join(sorted(str(name) for name in unknown_sections))
        raise ValueError(f"unknown configuration section(s): {names}")
    try:
        raw_model = normalize_model_config(dict(raw.get("model", {})))
        if "cone_windows" in raw_model:
            if not isinstance(raw_model["cone_windows"], list):
                raise ValueError("model cone_windows must be a list")
            raw_model["cone_windows"] = tuple(
                ConeWindowConfig(**value) if isinstance(value, dict) else value
                for value in raw_model["cone_windows"]
            )
        if raw.get("frame_refinement", CHECKPOINT_REFINEMENT) != CHECKPOINT_REFINEMENT:
            raise ValueError("C101 requires the original initialization metadata")
        config = TraceFormerConfig(
            profile=raw.get("profile", "C101"),
            resolution=ResolutionConfig(**raw.get("resolution", {})),
            model=ModelConfig(**raw_model),
            inference=InferenceConfig(**raw.get("inference", {})),
            dataset=DatasetConfig(**raw.get("dataset", {})),
            training=TrainingConfig(**normalize_training_config(raw.get("training", {}))),
            loss=LossConfig(**raw.get("loss", {})),
            evaluation=EvaluationConfig(**raw.get("evaluation", {})),
        )
    except TypeError as error:
        raise ValueError(f"invalid configuration keys: {error}") from error
    _path_value(config.dataset.root, "dataset root")
    _path_value(config.training.output_root, "output_root")
    dataset_root = Path(config.dataset.root)
    if not dataset_root.is_absolute():
        dataset_root = (config_path.parent / dataset_root).resolve()
    output_root = Path(config.training.output_root)
    if not output_root.is_absolute():
        output_root = (config_path.parent / output_root).resolve()
    config = replace(
        config,
        dataset=replace(config.dataset, root=dataset_root),
        training=replace(config.training, output_root=output_root),
    )
    return config.validate()


def normalize_model_config(value: dict[str, Any]) -> dict[str, Any]:
    """仅规范化已训练三锥权重的冗余元数据，不接纳旧模型结构。"""
    result = dict(value)
    if result.get("architecture") == "prefix_cone":
        for name in ("cone_heads", "layer_time_scales", "max_neighbors_per_cone", "direction_dropout"):
            result.pop(name, None)
    return result
