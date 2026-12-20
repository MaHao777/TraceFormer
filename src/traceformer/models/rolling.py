"""流式邻域使用三个游标，单个事件只入队一次。"""

import numpy as np

try:
    from numba import njit
except ImportError:
    # 没有编译器时仍使用同一份计算逻辑。
    def njit(fn):
        return fn


@njit
def _update(count, j, x, y, p, weight):
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            count[j, y + dy, x + dx, p] += weight


@njit
def advance(data, last, activity, count, queue, head, tail, bx, by, blocks, totals, limits, stride):
    # 8 个基础特征、三段 3×3 双极性计数、3 个背景特征。
    side, cells, channels, offset = 3, 9, 2, 8
    pad = (count.shape[2] - last.shape[1]) // 2
    base = offset + cells * channels * len(limits)
    out = np.empty((len(data), base + 3), np.float32)
    for i in range(len(data)):
        x, y, p = int(data[i, 0]), int(data[i, 1]), int(data[i, 3])
        time = data[i, 2]
        stamp, pol, old = last[y, x]
        gap = np.float32((time - stamp) * 8000)
        valid = stamp >= 0
        strength = 1 / (1 + gap / 10) if valid else 0.0
        last[y, x, 0] = time
        last[y, x, 1] = p
        last[y, x, 2] = strength
        row = out[i]
        row[0] = x % bx / bx
        row[1] = y % by / by
        row[2] = np.float32(time * blocks) % 1
        row[3] = p
        row[4] = strength * (p == pol)
        row[5] = strength * (p != pol)
        row[6] = old if valid else 0.0
        tick = int(np.float32(time * 160)) + 1
        weight = 0
        if activity[y, x, p, 0] != tick:
            activity[y, x, p, 0] = tick
            activity[y, x, p, 1] += 1
            weight = max(0, round((1 - np.log(activity[y, x, p, 1]) / 5.075174) * 256))
        if valid and gap < 40:
            base_weight = max(0, round((1 - np.log(activity[y, x, p, 1]) / 5.075174) * 256))
            bonus = base_weight * 2 if p == pol else base_weight // 4
            weight = bonus
        row[7] = weight / 256
        totals[0] += 1
        totals[1] += p
        total, positive, elapsed = totals[0], totals[1], time
        row[base] = positive / total
        row[base + 1] = np.log1p(total / (elapsed * 8000 + 25))
        # 当前事件只进入全局统计，像素计数仍取前缀。
        seen = activity[y, x, 0, 2]
        row[base + 2] = np.log1p(seen)
        activity[y, x, 0, 2] += 1
        x += pad
        y += pad
        if weight:
            queue[tail, 0] = time
            queue[tail, 1] = x
            queue[tail, 2] = y
            queue[tail, 3] = p
            queue[tail, 4] = weight
            tail += 1
            _update(count, 0, x, y, p, weight)
        levels = len(limits)
        for j in range(levels):
            while head[j] < tail and queue[head[j], 0] < np.float64(time) - limits[j] / 8000:
                item = queue[head[j]]
                a, b, sign, w = int(item[1]), int(item[2]), int(item[3]), int(item[4])
                _update(count, j, a, b, sign, -w)
                if j + 1 < levels:
                    _update(count, j + 1, a, b, sign, w)
                head[j] += 1
            for k in range(cells):
                a = x + stride * (k % side - side // 2)
                b = y + stride * (k // side - side // 2)
                for sign in range(channels):
                    row[offset + channels * (cells * j + k) + sign] = count[j, b, a, sign] / 256
    return tail, out


@njit
def pool_cpu(table, cells, step, width, height, spans):
    # 在 CPU 原地累加四角差，避免给每个锥截面展开四份特征。
    depth, stride, channels = table.shape
    out = np.zeros((len(cells), len(spans), channels), table.dtype)
    for i in range(len(cells)):
        x, y = cells[i] % width, cells[i] // width
        for k in range(len(spans)):
            radius, horizon = spans[k]
            row = out[i, k]
            for age in range(1, min(step, horizon) + 1):
                plane = table[(step - age) % depth]
                r = radius * age // horizon
                left, right = max(0, x - r), min(width, x + r + 1)
                top = max(0, y - r) * (width + 1)
                bottom = min(height, y + r + 1) * (width + 1)
                for c in range(channels):
                    row[c] += (
                        plane[bottom + right, c]
                        - plane[top + right, c]
                        - plane[bottom + left, c]
                        + plane[top + left, c]
                    )
    return out
