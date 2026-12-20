# TraceFormer

[English](README.md)

C101 使用运动先验约束多尺度时空锥注意力窗口，直接对原始事件分类，无后处理。

| 模型 | 输入与注意力 | 结构 | 参数量 | 选中轮次 | 阈值 |
|---|---|---|---:|---:|---:|
| [C101](configs/c101.yaml) | 仅使用到达前缀，过去锥 | C80 v6 | 97,859 | 45 | 0.75 |

C101 在 6 × 6 像素、50 毫秒的块上使用两层注意力。三组锥窗的最大空间半径和历史步数分别为 (5, 2)、(3, 4)、(2, 8)，空间范围随历史距离扩大。首事件建立当前块的查询，已结束的块提供历史摘要。每个事件到达即可分类，无需等待块结束。

## 快速使用

在仓库或解压目录的根目录执行命令。使用 Python 3.10–3.12，CPU 流式加速依赖 Numba，首次调用包含编译开销。

```powershell
python -m pip install -e ".[stream]"
python scripts/demo_causal.py
```

```python
from traceformer import MillisecondStream, load_config, load_model

model, state = load_model(load_config())
stream = MillisecondStream(model)
# 每台相机保留一个实例。每行依次为 x、y、相对采集起点的毫秒数、极性。
prob = stream.push([[12, 18, 0., 1], [13, 19, 2., 0]]).sigmoid()
mask = prob >= state["decision_threshold"]
```

时间非递减，同一时间戳按到达顺序处理。每包可以只有一个事件。连续毫秒流每 8 秒按训练时钟重置历史，跨段信息会丢失。单条已归一化的序列可使用 `CausalStream`，时间列传 `t_ms / 8000`。

## 预测和评估

EV-UAV 根目录包含 `train`、`val`、`test`。每个 NPZ 包含一维结构数组 `ev`，坐标 x 为 0–345、y 为 0–259，时间 t 为 0–8000 毫秒，极性 p 为 0 或 1。训练和评估还需 `label` 和目标编号 `name`。预测可使用无标注目录。每次指定新的输出目录。

```powershell
$data = "data/ev-uav"
traceformer-predict --input-dir "$data/test" --output-dir outputs/prediction
traceformer-evaluate --data-root $data --split test --output-dir outputs/c101_test
```

默认使用 CPU，每包 512 个事件，可用 --packet-events 调整。阈值读取自[权重](weights/c101.pt)。预测按原顺序写入 predictions/*.npz，指标写入 metrics.json。

### EV-UAV 测试结果

24 条序列，共 2,074,586 个事件。按 `competition` 统计，ACC 为正事件召回率，Pd 按目标帧计，Fa 按 50 毫秒帧内误警连通域计。多轮开发曾查看公开测试集，表中为单种子研发结果。

| 模型 | IoU | ACC | Pd | Fa（单位 10⁻⁴） | Score |
|---|---:|---:|---:|---:|---:|
| C101 流式 | 91.8955% | 96.5298% | 97.0352% | 0.067527 | 0.948872 |

## 服务器复现

使用种子 37 训练 48 轮，按验证评分选取 best.pt，再用验证集校准阈值。

```powershell
$data = "data/ev-uav"
$run = "outputs/retrain_c101"
traceformer-train --config configs/c101.yaml --device cuda --data-root $data --output-dir $run
traceformer-evaluate --config "$run/config.yaml" --checkpoint "$run/best.pt" --data-root $data --split val --output-dir "$run/final_val"
python scripts/select_validation_threshold.py $run --data-root $data --low-fa
traceformer-evaluate --config "$run/config.yaml" --checkpoint "$run/calibrated.pt" --data-root $data --split test --output-dir "$run/test"
```
