"""TraceFormer 保留全部正样本，同时选择高分和随机背景。"""

import torch

from traceformer.training.sampling import sample_event_indices


def test_hard_negatives():
    # 两个背景名额中，一个固定留给得分最高的负样本。
    indices = sample_event_indices(
        torch.tensor([1, 0, 0, 0, 0]),
        logits=torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0]),
        background_ratio=2,
        hard_negative_fraction=0.5,
        generator=torch.Generator().manual_seed(37),
    )
    assert len(indices) == len(indices.unique()) == 3
    assert {0, 4} <= set(indices.tolist())
