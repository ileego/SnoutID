# -*- coding: utf-8 -*-
"""
inference.py
------------------------------------------------------------
最简单直接的"拿两张照片，判断是不是同一只狗"的小工具，
可以理解成是给后端 Go 服务调用的算法逻辑的 Python 原型版本
（正式上线时，会把这个逻辑用 export_onnx.py 导出成 ONNX 模型，
再用 ONNX Runtime 在服务里调用，速度更快，也不用装一整个 PyTorch 环境）。

用法：
    python inference.py --checkpoint checkpoints/best.pth \\
        --image1 path/to/dog_a_photo1.jpg \\
        --image2 path/to/dog_a_photo2.jpg \\
        --threshold 0.62
"""

import argparse
import torch
from PIL import Image

from dataset import get_eval_transform
from model import NosePrintBackbone


def parse_args():
    parser = argparse.ArgumentParser(description="狗鼻纹识别 - 单次比对推理")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pth")
    parser.add_argument("--image1", type=str, required=True)
    parser.add_argument("--image2", type=str, required=True)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--threshold", type=float, default=0.6,
                         help="判断阈值，建议用 evaluate.py 跑出来的『推荐相似度阈值』")
    return parser.parse_args()


def load_backbone(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    backbone = NosePrintBackbone(
        embedding_dim=checkpoint["embedding_dim"],
        backbone_name=checkpoint["backbone_name"],
        pretrained=False,
    )
    backbone.load_state_dict(checkpoint["backbone"])
    backbone.to(device)
    backbone.eval()
    return backbone


@torch.no_grad()
def get_embedding(backbone, image_path, transform, device):
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0).to(device)
    embedding = backbone(img)
    return embedding.cpu().numpy()[0]


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone = load_backbone(args.checkpoint, device)
    transform = get_eval_transform(args.img_size)

    emb1 = get_embedding(backbone, args.image1, transform, device)
    emb2 = get_embedding(backbone, args.image2, transform, device)

    import numpy as np
    similarity = float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-8))

    is_same = similarity >= args.threshold

    print("================ 比对结果 ================")
    print(f"图片1: {args.image1}")
    print(f"图片2: {args.image2}")
    print(f"相似度分数: {similarity:.4f}  （范围 -1 ~ 1，越接近 1 越像同一只狗）")
    print(f"判断阈值: {args.threshold}")
    print(f"结论: {'✅ 判定为同一只狗' if is_same else '❌ 判定为不同的狗'}")
    print("=============================================")


if __name__ == "__main__":
    main()
