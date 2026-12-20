import pytest
import torch

from traceformer.config import load_config
from traceformer.models.causal_stream import CausalStream
from traceformer.variants import build_model


@torch.inference_mode()
def test_causal_arrival():
    torch.manual_seed(37)
    model = build_model(load_config()).eval()
    assert sum(p.numel() for p in model.parameters()) == 97859
    # 相同时戳的重复事件、边界坐标、空档、环形缓存回绕。
    x = torch.rand(1800, 4)
    x[:, :2] = (x[:, :2] * 16).floor()
    x[:, 3] = x[:, 3].round()
    x[:, 2] = torch.arange(len(x)).div(4, rounding_mode="floor") / 640
    x[:3, :2] = torch.tensor([345, 259])
    x[-2:, 2] = 1.0
    before = model(x[:713])["event_logits"]
    scores = model(x)["event_logits"]
    torch.testing.assert_close(before, scores[:713], atol=1e-4, rtol=1e-5)
    st = CausalStream(model)
    assert not st.push(x[:0]).numel()
    actual = torch.cat([st.push(packet) for packet in x.split([1, 2, 710, 960, 127])])
    torch.testing.assert_close(actual, scores, atol=1e-4, rtol=1e-5)
    with pytest.raises(ValueError):
        st.push(x[:1])
    # 不同样本的像素状态不能混在一起。
    mixed = model(x.repeat(2, 1), torch.arange(2).repeat_interleave(len(x)))["event_logits"]
    torch.testing.assert_close(mixed, scores.repeat(2), atol=1e-4, rtol=1e-5)


def test_prior_only_patch():
    # 首事件没有邻域证据，同时间到达的第二个事件只能看到首事件。
    config = load_config()
    stream = CausalStream(build_model(config))
    events = torch.tensor([[4.0, 4.0, 0.0, 1.0], [5.0, 4.0, 0.0, 1.0]])
    patches = stream._local(events.numpy())[:, 8:-3]
    expected = torch.zeros_like(patches)
    expected[1, 9] = torch.tensor(2.0).log()
    torch.testing.assert_close(patches, expected)


def test_c101_initialization_and_gradients():
    # 取自清理前的 CPU 初始化，防止更改层顺序导致训练起点漂移。
    torch.manual_seed(37)
    model = build_model(load_config())
    torch.testing.assert_close(
        model.tokenizer.event_encoder[0].weight[0, :2],
        torch.tensor([-0.1160549447, 0.0757721663]),
    )
    torch.testing.assert_close(
        model.decoder.projection.weight[0, :2],
        torch.tensor([-0.0090019107, 0.0579589158]),
    )
    # 多个历史块参与末层查询，检查自定义前缀和反向传播。
    events = torch.tensor([[0.0, 0.0, 0.0, 1.0], [6.0, 1.0, 0.007, 0.0], [3.0, 2.0, 0.015, 1.0]])
    model(events)["event_logits"].square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
