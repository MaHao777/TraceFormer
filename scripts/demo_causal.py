"""用毫秒时间戳逐包调用因果模型。"""
import torch

from traceformer import MillisecondStream, load_config, load_model

if __name__ == "__main__":
    # 从仓库根目录读取 TraceFormer 的发布配置和验证集校准权重。
    model, state = load_model(load_config())
    torch.set_num_threads(4)
    stream = MillisecondStream(model)
    # 接相机时将示例包换成连续输入，保留同一个流实例。
    for packet in ([[12, 18, 0., 1]], [[13, 19, 2., 0], [14, 19, 53., 1]]):
        probabilities = stream.push(packet).sigmoid()
        print(probabilities.tolist(), (probabilities >= state["decision_threshold"]).tolist())
