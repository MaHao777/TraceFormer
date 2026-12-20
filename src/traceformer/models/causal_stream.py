"""历史锥增量推理。每段以首帧时钟为起点，输入与训练集一致的归一化事件。"""

import numpy as np
import torch

from .causal import patch_values
from .prefix_cone import PrefixSample, _rectangle_indices
from .rolling import advance, pool_cpu


class CausalStream:
    def __init__(self, model):
        self.model = model.eval()
        t = model.tokenizer
        if not t.causal:
            raise ValueError("需要因果权重")
        self.device = next(model.parameters()).device
        self.windows = model.encoder.layers[0].attention.windows
        self.fast_cpu = self.device.type == "cpu" and hasattr(pool_cpu, "py_func")
        self.spans = np.asarray([(w.spatial_radius, w.time_horizon) for w in self.windows])
        self.depth = max(w.time_horizon for w in self.windows)
        self.width, self.height = t.num_x_blocks, t.num_y_blocks
        self.step = -1
        self.last_time = -1.0
        # 每个像素只保存最近一次触发和上一间隔，不保留完整序列。
        self.last = np.full((t.height, t.width, 3), -1.0, np.float32)
        self.activity = np.zeros((t.height, t.width, 2, 3), np.int32)
        self.totals = np.zeros(2, np.float64)
        self.queue = np.empty((1024, 5), np.float32)
        self.limits = np.asarray(t.roll_limits)
        self.head = np.zeros(len(self.limits), np.int64)
        self.tail = 0
        border = 2 * t.stride + 4
        self.count = np.zeros((len(self.limits), t.height + border, t.width + border, 2), np.int32)
        self.params = torch.empty((self.width * self.height, t.event_embed_dim + 1), device=self.device)
        self.accum = self.params.new_zeros((len(self.params), t.event_embed_dim + 7))
        self.seen = torch.zeros(len(self.params), dtype=torch.bool, device=self.device)
        shape = (len(model.encoder.layers), self.height, self.width, t.token_dim + 2)
        self.grid = torch.zeros(shape, device=self.device)
        self.stride = (self.height + 1) * (self.width + 1)
        self.tables = torch.zeros(
            (len(self.grid), self.depth, self.stride, t.token_dim + 2),
            device=self.device,
            dtype=torch.float64 if self.device.type == "cpu" else torch.float32,
        )

    def _local(self, events):
        t = self.model.tokenizer
        if self.tail + len(events) > len(self.queue):
            # 只在队列空间不足时压紧，保留尚未过期的历史。
            start = self.head[-1]
            size = self.tail - start
            queue = np.empty((max(len(self.queue), 2 * (size + len(events))), 5), np.float32)
            queue[:size] = self.queue[start : self.tail]
            self.queue, self.tail = queue, size
            self.head -= start
        self.tail, out = advance(
            events,
            self.last,
            self.activity,
            self.count,
            self.queue,
            self.head,
            self.tail,
            t.spatial_block_size_x,
            t.spatial_block_size_y,
            t.num_time_blocks,
            self.totals,
            self.limits,
            t.stride,
        )
        result = torch.from_numpy(out).to(self.device)
        result[:, 8:-3] = patch_values(result[:, 8:-3], result[:, :8])
        return result

    def _advance(self, step):
        if step == self.step:
            return
        if self.step >= 0:
            # 当前时间块结束后才将聚合特征加入历史。
            xy = self.seen.nonzero().flatten()
            buf = self.accum[xy]
            count = buf[:, :1].clone()
            buf /= count
            buf[:, :1] = count.log1p()
            self._insert(xy, buf[:, 7:], buf[:, :7], closing=True)
            self.accum.zero_()
            # 当前层只对已经结束的历史块读取积分图。
            spatial = self.grid.cumsum(1, dtype=self.tables.dtype).cumsum(2)
            slot = self.tables[:, self.step % self.depth].view(
                len(self.grid), self.height + 1, self.width + 1, -1
            )
            slot[:, 1:, 1:] = spatial
            self.grid.zero_()
        for k in range(self.step + 1, step):
            self.tables[:, k % self.depth].zero_()
        self.seen.zero_()
        self.step = step

    def _insert(self, xy, local, raw, closing=False):
        t = self.model.tokenizer
        x, y = xy % self.width, xy // self.width
        pos = torch.stack(
            (
                x / (self.width - 1),
                y / (self.height - 1),
                torch.full_like(x, self.step) / (t.num_time_blocks - 1),
            ),
            dim=1,
        )
        tokens = t._project_token(local, raw[:, :7], t.position_encoder(pos))
        if not self.fast_cpu:
            xyz = torch.stack((x, y, torch.full_like(x, self.depth)), dim=1)
            sample = PrefixSample(xy, xyz, xy, (self.depth + 1, self.height, self.width))
            corners = []
            for w in self.windows:
                q = _rectangle_indices(sample, w, 0, len(x))
                corners.append((q + self.step * self.stride) % (self.depth * self.stride))
        for index, layer in enumerate(self.model.encoder.layers):
            last = index == len(self.grid) - 1
            if not closing and not last:
                continue
            a = layer.attention
            norm = layer.attention_norm(tokens)
            if closing:
                weight = a.local_gate(a.pool_weight(norm))
                self.grid[index, y, x] = torch.cat(
                    (a.pool_value(norm) * weight, weight, torch.ones_like(weight)), dim=1
                )
            if closing and last:
                return
            if self.fast_cpu:
                sums = torch.from_numpy(
                    pool_cpu(
                        self.tables[index].numpy(), xy.numpy(), self.step, self.width, self.height, self.spans
                    )
                )
            else:
                table = self.tables[index].flatten(0, 1)
                sums = torch.stack(
                    [
                        (table[q[..., 0]] - table[q[..., 1]] - table[q[..., 2]] + table[q[..., 3]]).sum(1)
                        for q in corners
                    ],
                    dim=1,
                )
            sums = sums.float()
            counts = sums[..., -1]
            values = sums[..., :-2] / sums[..., -2:-1].clamp_min(a.min_weight_sum)
            values = torch.where(counts[..., None] > 0, values, 0.0)
            tokens = layer.update(tokens, a.fuse_summaries(norm, values, counts))
        self.params[xy] = self.model.decoder.projection(self.model.encoder.final_norm(tokens))
        self.seen[xy] = True

    @torch.inference_mode()
    def push(self, events):
        # 支持单事件和任意分包，返回本次到达事件的原始分数。
        t = self.model.tokenizer
        if events.ndim != 2 or events.shape[1] != 4:
            raise ValueError("每行需要 x、y、归一化时间和极性四列")
        data = events.detach().to(device="cpu", dtype=torch.float32).numpy()
        if not len(data):
            return self.params.new_empty(0)
        times = data[:, 2]
        if (
            times[0] < self.last_time
            or times[0] < 0
            or times[-1] > 1
            or (np.diff(times) < 0).any()
            or not np.isfinite(data).all()
            or (data[:, :2] != np.floor(data[:, :2])).any()
            or (data[:, :2] < 0).any()
            or (data[:, :2] >= [t.width, t.height]).any()
            or not np.isin(data[:, 3], [0, 1]).all()
        ):
            raise ValueError("事件必须按时间排序且位于当前采集范围内")
        self.last_time = times[-1]
        raw = self._local(data)
        local = t.event_encoder(raw)
        steps = np.minimum((times * t.num_time_blocks).astype(int), t.num_time_blocks - 1)
        xy = (data[:, 1].astype(int) // t.spatial_block_size_y) * self.width + data[:, 0].astype(
            int
        ) // t.spatial_block_size_x
        scores = []
        start = 0
        for end in [*list(np.flatnonzero(np.diff(steps)) + 1), len(steps)]:
            self._advance(int(steps[start]))
            cells, first = np.unique(xy[start:end], return_index=True)
            cells = torch.as_tensor(cells, device=self.device, dtype=torch.long)
            new = ~self.seen[cells]
            if new.any():
                ids = torch.as_tensor(first + start, device=self.device)[new]
                self._insert(cells[new], local[ids], raw[ids])
            indices = torch.as_tensor(xy[start:end], device=self.device, dtype=torch.long)
            readout = local[start:end]
            # 预留首列累计块内事件数，另六列与训练历史统计一致。
            stats = local[start:end, 1:7]
            buf = torch.cat((local.new_ones((end - start, 1)), stats, local[start:end]), 1)
            self.accum.index_add_(0, indices, buf)
            params = self.params[indices]
            scores.append((params[:, :-1] * readout).sum(1) + params[:, -1])
            start = end
        return torch.cat(scores)


class MillisecondStream:
    """持续接收从采集起点计时的毫秒事件，按训练时的 8 秒时钟重置状态。"""

    def __init__(self, model):
        self.stream = CausalStream(model)
        self.period = 0
        self.last_ms = 0.0

    @torch.inference_mode()
    def push(self, events):
        # 时钟边界由固定采集周期决定，不以最后一个事件估计时长。
        data = torch.as_tensor(events, dtype=torch.float64, device="cpu")
        if data.ndim != 2 or data.shape[1] != 4:
            raise ValueError("每行需要 x、y、毫秒时间和极性四列")
        if not len(data):
            return self.stream.push(data)
        ms = data[:, 2]
        if not ms.isfinite().all() or ms[0] < self.last_ms or (ms.diff() < 0).any():
            raise ValueError("时间戳须为非负、非递减的毫秒数")
        periods = (ms / 8000).floor().long()
        outputs = []
        start = 0
        for end in [*(periods.diff().nonzero().flatten() + 1).tolist(), len(data)]:
            period = periods[start].item()
            if self.period != period:
                self.stream = CausalStream(self.stream.model)
                self.period = period
            batch = data[start:end].clone()
            batch[:, 2] = (batch[:, 2] - period * 8000) / 8000
            outputs.append(self.stream.push(batch))
            self.last_ms = ms[end - 1].item()
            start = end
        return torch.cat(outputs)
