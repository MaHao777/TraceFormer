"""只用验证集选定一个固定分类阈值，权重沿用训练时按验证评分选出的 best.pt。"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from traceformer.config import load_config
from traceformer.data import NPZEventDataset
from traceformer.training.engine import _metrics_at_threshold


def margin(metrics):
    # 各项按允许的错误率归一，避免准确率和虚警率量纲不同。
    return min((metrics["iou"] - .9149) / .0851,
               (metrics["seg_acc"] - .9569) / .0431,
               (metrics["pd"] - .9573) / .0427,
               (.000006 - metrics["fa"]) / .000006)


def choose_threshold(candidates, low_fa):
    # 只在验证集 IoU 峰值附近比较虚警；不满足约束时沿用原规则。
    baseline = max(candidates, key=lambda r: (r["margin"], r["score"]))
    peak = max(r["iou"] for r in candidates)
    feasible = [r for r in candidates if r["margin"] > 0 and r["iou"] >= peak - .001]
    if low_fa and feasible:
        return min(feasible, key=lambda r: (r["fa"], -r["iou"])), baseline
    return baseline, baseline


def select(folder, data_root, config_path, low_fa=False):
    config = load_config(config_path)
    checkpoint = folder / "best.pt"
    val = folder / "final_val"
    report = json.loads((val / "metrics.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if (report["split"] != "val" or not report["independent_counts_verified"]
            or report["checkpoint_sha256"] != digest):
        raise ValueError("验证来源与权重不匹配")
    dataset = NPZEventDataset(data_root / "val", width=config.resolution.width,
                              height=config.resolution.height, duration_ms=config.dataset.duration_ms)
    if len(dataset) != 24 or len(report["files"]) != len(dataset):
        raise ValueError("验证集不完整")
    rows = []
    for seq in dataset:
        name = seq.source_path.name
        source = hashlib.sha256(seq.source_path.read_bytes()).hexdigest()
        with np.load(val / "predictions" / name) as saved:
            if str(saved["source_sha256"].item()) != source or report["files"][name]["source_sha256"] != source:
                raise ValueError(f"序列校验失败 {name}")
            rows.append((torch.from_numpy(saved["event_probabilities"]), seq))
    # 先在原始概率上比较，避免逆 sigmoid 带来的舍入差异。
    torch.set_num_threads(2)
    candidates = []
    for threshold in sorted({i / 100 for i in range(1, 100)} | {report["threshold"]}):
        binary = [(torch.where(p >= threshold, 1., -1.), seq) for p, seq in rows]
        metrics = _metrics_at_threshold(binary, config, .5)["competition"]
        if threshold == report["threshold"] and metrics["counts"] != report["competition"]["counts"]:
            raise ValueError("原阈值无法复现验证计数")
        candidates.append(dict(threshold=threshold, margin=margin(metrics), **metrics))
    best, baseline = choose_threshold(candidates, low_fa)
    model = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model["decision_threshold"] = best["threshold"]
    # 原始 checkpoint 完整保留；选定的阈值随单模型一起保存。
    torch.save(model, folder / "calibrated.pt")
    record = {"source_sha256": digest, "epoch": model["epoch"], "best": best, "grid": candidates,
              "rule": "low_fa_near_peak" if low_fa else "max_margin", "max_margin": baseline}
    (folder / "selection.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--low-fa", action="store_true")
    parser.add_argument("--data-root", type=Path, default=Path("../EV-UAV-dataset"))
    parser.add_argument("--config", type=Path, help="默认使用该次训练保存的 config.yaml")
    args = parser.parse_args()
    select(args.folder, args.data_root, args.config or args.folder / "config.yaml", args.low_fa)
