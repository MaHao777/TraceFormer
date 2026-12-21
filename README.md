# TraceFormer

[中文说明](README.zh-CN.md)

TraceFormer classifies each event using motion-guided multiscale spatiotemporal cone attention without postprocessing.

The [release configuration](configs/traceformer.yaml) defines a 97,859-parameter model. The checkpoint from epoch 45 uses a validation-calibrated threshold of 0.75.

TraceFormer uses two layers over 6 × 6 pixel blocks spanning 50 ms. Its three (maximum radius, history length) pairs in block units are (5, 2), (3, 4) and (2, 8). The first event fixes the block query. Only completed blocks enter the history. Each arrival can be classified immediately.

## Quick start

Run from the repository root with Python 3.10–3.12. The stream extra installs Numba for CPU acceleration. The first call includes compilation.

```powershell
python -m pip install -e ".[stream]"
python scripts/demo_causal.py
```

```python
from traceformer import MillisecondStream, load_config, load_model

model, state = load_model(load_config())
stream = MillisecondStream(model)
# 每台相机保留一个实例，按到达顺序传入 x、y、毫秒时间和极性。
prob = stream.push([[12, 18, 0., 1], [13, 19, 2., 0]]).sigmoid()
mask = prob >= state["decision_threshold"]
```

Keep one stream per sensor. Send rows of x, y, elapsed milliseconds and polarity in arrival order. Timestamps may tie. The stream resets its history every 8 s to match the training clock, losing context across boundaries. For a single normalized sequence, use `CausalStream` with time divided by 8000.

## Prediction and evaluation

Each EV-UAV split contains NPZ files with a structured array named `ev`. Coordinates are integer pixels within 346 × 260, polarity `p` is 0 or 1, and `t` is nondecreasing in [0, 8000] ms. Training and evaluation also require `label` and object ID `name`. Use a fresh output directory for each command.

```powershell
$data = "data/ev-uav"
traceformer-predict --input-dir "$data/test" --output-dir outputs/prediction
traceformer-evaluate --data-root $data --split test --output-dir outputs/traceformer_test
```

CPU inference defaults to 512 events per packet. Use --packet-events to adjust. The [checkpoint](weights/traceformer.pt) includes the validation threshold. Predictions retain event order in predictions/*.npz. See metrics.json for scores.

### EV-UAV test results

The 24 sequences contain 2,074,586 events. Under the competition protocol, ACC is positive-event recall, Pd is object-frame detection probability and Fa counts false components in 50 ms frames. These are single-seed development results from a public test set consulted across multiple iterations.

| Model | IoU | ACC | Pd | Fa (10⁻⁴) | Score |
|---|---:|---:|---:|---:|---:|
| TraceFormer streaming | 91.8955% | 96.5298% | 97.0352% | 0.067527 | 0.948872 |

## Server reproduction

Train for 48 epochs with seed 37. Select the best validation score and calibrate on validation only.

```powershell
$data = "data/ev-uav"
$run = "outputs/retrain_traceformer"
traceformer-train --config configs/traceformer.yaml --device cuda --data-root $data --output-dir $run
traceformer-evaluate --config "$run/config.yaml" --checkpoint "$run/best.pt" --data-root $data --split val --output-dir "$run/final_val"
python scripts/select_validation_threshold.py $run --data-root $data --low-fa
traceformer-evaluate --config "$run/config.yaml" --checkpoint "$run/calibrated.pt" --data-root $data --split test --output-dir "$run/test"
```
