"""仅按到达顺序读取像素邻域，时间相同也不提前读取。"""

import torch


def causal_features(x, y, time, polarity, batch, tok):
    n = len(x)
    order = torch.arange(n, device=x.device)
    pad = tok.stride + 2
    width = tok.width + 2 * pad
    pixel = (batch * (tok.height + 2 * pad) + y.long() + pad) * width + x.long() + pad
    # 同像素历史间隔，分组内保持原始到达顺序。
    idx = pixel.argsort(stable=True)
    prev = order.clone()
    prev[idx[1:]] = idx[:-1]
    valid = (pixel[prev] == pixel) & (prev < order)
    gap = (time - time[prev]) * 8000
    same = polarity == polarity[prev]
    strength = valid.float() / (1 + gap / 10)
    basic = torch.stack(
        (
            x.remainder(tok.spatial_block_size_x) / tok.spatial_block_size_x,
            y.remainder(tok.spatial_block_size_y) / tok.spatial_block_size_y,
            (time * tok.num_time_blocks).frac(),
            polarity,
            strength * same,
            strength * ~same,
            strength[prev] * valid,
            (gap < 2).float() * valid,
        ),
        dim=1,
    )

    # 每个事件写入九个覆盖它的邻域。
    offsets = pixel.new_tensor([i * width + j for i in (-1, 0, 1) for j in (-1, 0, 1)])
    # 仅按已到达的同极性活跃时间格累计频率，整数权重避免前缀相减误差。
    site = pixel * 2 + (polarity > 0).long()
    ids = site.argsort(stable=True)
    ticks = (time[ids] * 160).long()
    change = torch.ones_like(order)
    change[1:] = ((site[ids[1:]] != site[ids[:-1]]) | (ticks[1:] != ticks[:-1])).long()
    unique = ids[change.bool()]
    sites = site[unique]
    ranks = torch.arange(len(unique), device=x.device)
    start = torch.searchsorted(sites, sites)
    weight = order.new_zeros(n)
    weight[unique] = ((1 - (ranks - start + 1).float().log() / 5.075174) * 256).round().long()
    # 短时同极性连发增加局部证据，异极性反复触发降权。
    rank = change.cumsum(0) - 1
    original = weight[unique][rank]
    scaled = torch.where(same[ids], original * 2, original // 4)
    weight[ids] = torch.where((valid & (gap < 40))[ids], scaled, weight[ids])
    keep = weight > 0
    basic[:, 7] = weight.float() / 256
    keys = (pixel[keep, None] + offsets) * (n + 1) + order[keep, None]
    keys = keys.flatten().sort().values
    source = keys % (n + 1)
    positive = (polarity[source] > 0).int()
    positive = weight[source] * (1 + positive.long() * (1 << 32))
    prefix = torch.cat((positive.new_zeros((1,) + positive.shape[1:]), positive.cumsum(0)))
    # 用时间下界与到达索引共同限定三个已发生的区间。

    # 三段时间窗共享同一组九宫格中心。
    stamps = batch.double() * 2 + time.double()
    base = (pixel[:, None] + offsets * tok.stride) * (n + 1)
    ends = torch.searchsorted(keys, base + (order + 1)[:, None])
    parts = []
    for ms in tok.roll_limits:
        start = torch.searchsorted(stamps, stamps - ms / 8000)
        left = torch.searchsorted(keys, base + start[:, None])
        pos = prefix[ends] - prefix[left]
        total, pos = pos % (1 << 32), pos >> 32
        counts = torch.stack((total - pos, pos), dim=-1).float() / 256
        parts.append(counts.flatten(1))
        ends = left
    spatial = torch.cat(parts, dim=1)
    parts = [basic, patch_values(spatial, basic)]
    # 只读样本前缀的极性偏置、事件速率和同像素历史触发数。
    first = torch.searchsorted(batch.contiguous(), batch.contiguous())
    elapsed = time
    total = order + 1 - first
    sums = torch.nn.functional.pad(polarity.long().cumsum(0), (1, 0))
    mean = (sums[1:] - sums[first]) / total
    rate = (total / (elapsed * 8000 + 25)).log1p()
    seen = order.new_empty(n)
    seen[idx] = order - torch.searchsorted(pixel[idx], pixel[idx])
    activity = seen.float()
    parts.append(torch.stack((mean, rate, activity.log1p()), dim=1))
    return torch.cat(parts, dim=1)


def patch_values(spatial, basic):
    # 步幅为三时仅最近区间的中心格含当前事件，按极性扣除自身权重。
    polarity = basic[:, 3]
    spatial[:, 8:10] -= torch.stack((1 - polarity, polarity), 1) * basic[:, 7:8]
    return spatial.log1p()
