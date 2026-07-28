# -*- coding: utf-8 -*-
"""
export_onnx.py
------------------------------------------------------------
把训练好的 PyTorch 模型转换成 ONNX 格式。

为什么要转 ONNX？
    训练用 PyTorch 很方便，但线上服务如果也装一整个 PyTorch 环境会比较重、
    启动慢。转成 ONNX 之后，可以用更轻量的 ONNX Runtime（Python/C++/Go 都有
    对应的库）来加载和推理，速度更快，部署也更简单，是业内很常见的做法。

导出之后，后端架构方案里提到的"算法服务层"就可以直接加载这个 .onnx 文件，
对外提供一个"输入图片 -> 输出特征向量"的 gRPC/HTTP 接口。

用法：
    python export_onnx.py --checkpoint checkpoints/best.pth --output nose_print_model.onnx
"""

import argparse
import torch

from model import NosePrintBackbone


def parse_args():
    parser = argparse.ArgumentParser(description="导出 ONNX 模型")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pth")
    parser.add_argument("--output", type=str, default="nose_print_model.onnx")
    parser.add_argument("--img_size", type=int, default=224)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cpu")  # 导出用 CPU 就够了，不需要 GPU

    checkpoint = torch.load(args.checkpoint, map_location=device)
    backbone = NosePrintBackbone(
        embedding_dim=checkpoint["embedding_dim"],
        backbone_name=checkpoint["backbone_name"],
        pretrained=False,
    )
    backbone.load_state_dict(checkpoint["backbone"])
    backbone.eval()

    # 构造一个符合输入尺寸的"假图片"，ONNX 导出需要跑一次前向传播来记录计算图
    dummy_input = torch.randn(1, 3, args.img_size, args.img_size)

    torch.onnx.export(
        backbone,
        dummy_input,
        args.output,
        input_names=["image"],
        output_names=["embedding"],
        dynamic_axes={
            "image": {0: "batch_size"},      # 支持之后一次传入多张图片（批量推理）
            "embedding": {0: "batch_size"},
        },
        opset_version=17,
    )

    print(f"导出完成: {args.output}")
    print("后端服务可以用 ONNX Runtime 加载这个文件，输入 shape 为 "
          f"[batch, 3, {args.img_size}, {args.img_size}] 的归一化图片，"
          "输出 shape 为 [batch, embedding_dim] 的特征向量。")
    print("Go 端可以用 github.com/yalue/onnxruntime_go 或者起一个独立的 "
          "Python/C++ 推理微服务，通过 gRPC 暴露给 Go 业务服务调用。")


if __name__ == "__main__":
    main()
