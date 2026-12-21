"""发布权重、训练配置和分包推理入口的回归检查。"""
import json
import sys

import numpy as np
import pytest

from traceformer import TraceFormerConfig, cli, load_config, load_model


def test_release():
    # 核对发布权重和固定模型。
    cfg = load_config()
    model, state = load_model(cfg)
    assert cfg == TraceFormerConfig.default()
    assert model.tokenizer.causal
    assert state["model_name"] == "TraceFormer"
    assert sum(p.numel() for p in model.parameters()) == 97859
    assert (state["epoch"], state["decision_threshold"]) == (45, .75)


def test_checkpoint_identity(tmp_path):
    # 即使参数形状一致，也拒绝其他模型的权重。
    import torch

    cfg = load_config()
    state = torch.load(cfg.default_checkpoint, weights_only=True)
    state["model_name"] = "other"
    path = tmp_path / "other.pt"
    torch.save(state, path)
    with pytest.raises(ValueError, match="TraceFormer"):
        load_model(cfg, path)


@pytest.mark.parametrize("options,packet", [
    ([], 512),
    (["--packet-events", "1"], 1),
])
def test_predict(tmp_path, monkeypatch, options, packet):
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
    assert report["model_name"] == "TraceFormer" and report["packet_events"] == packet
    assert report["device"] == "cpu" and not report["postprocessing"]
    with np.load(dest / "predictions/example.npz") as result:
        assert result["prediction"].shape == (len(data),)
        np.testing.assert_array_equal(result["prediction"], result["event_probabilities"] >= report["threshold"])


def test_train_config_only(tmp_path, monkeypatch):
    # 仅截获配置，不运行训练或更新任何参数。
    def capture(config, **kwargs):
        assert config.training.time_scale_range == .35 and config.training.epochs == 48
        assert config.training.device == "cuda"
        return {}

    monkeypatch.setattr(cli, "_run_training_impl", capture)
    monkeypatch.setattr(sys, "argv", ["traceformer-train", "--output-dir", str(tmp_path / "out")])
    cli.train()
