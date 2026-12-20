"""发布配置、历史权重和真实分包入口的回归检查。"""
import json
import sys

import numpy as np
import pytest

from traceformer import TraceFormerConfig, build_model, cli, load_config, load_model


def test_release():
    # 核对发布权重和固定模型。
    cfg = load_config()
    model, state = load_model(cfg)
    assert cfg == TraceFormerConfig.default() and cfg.profile == "C101"
    assert model.tokenizer.causal
    assert build_model(cfg).ablation_spec == state["ablation"] == {"variant": "C80", "version": 6}
    assert sum(p.numel() for p in model.parameters()) == 97859
    assert (state["epoch"], state["decision_threshold"]) == (45, .75)


def test_profile_conflict():
    # 即使参数形状完全相同，也不能把 C35 当作 C101。
    with pytest.raises(ValueError, match="C80"):
        build_model(load_config(), variant="C35")


@pytest.mark.parametrize("name,options,packet", [
    ("C101", [], 512),
    ("C101", ["--packet-events", "1"], 1),
])
def test_predict_profile(tmp_path, monkeypatch, name, options, packet):
    # 不提供标注、实验目录和显式权重，测试对外命令本身。
    source = tmp_path / "input"
    source.mkdir()
    data = np.array([(1, 2, 0., 0), (2, 2, 0., 1), (3, 2, 53., 1)],
                    dtype=[("x", "i2"), ("y", "i2"), ("t", "f8"), ("p", "i1")])
    np.savez(source / "example.npz", ev=data)
    dest = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["traceformer-predict", "--input-dir", str(source),
                                     "--output-dir", str(dest), "--num-threads", "2", *options])
    cli.predict()
    report = json.loads((dest / "metrics.json").read_text(encoding="utf-8"))
    assert report["profile"] == name and report.get("packet_events") == packet
    assert report["device"] == "cpu" and not report["postprocessing"]
    with np.load(dest / "predictions/example.npz") as result:
        assert result["prediction"].shape == (len(data),)
        np.testing.assert_array_equal(result["prediction"], result["event_probabilities"] >= report["threshold"])


def test_train_config_only(tmp_path, monkeypatch):
    # 仅截获配置，不运行训练或更新任何参数。
    def capture(config, *, ablation, **kwargs):
        assert config.profile == "C101" and ablation.variant == "C80"
        assert config.training.time_scale_range == .35 and config.training.epochs == 48
        assert config.training.device == "cuda"
        return {}

    monkeypatch.setattr(cli, "_run_training_impl", capture)
    monkeypatch.setattr(sys, "argv", ["traceformer-train", "--output-dir", str(tmp_path / "out")])
    cli.train()
