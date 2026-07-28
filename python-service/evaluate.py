# -*- coding: utf-8 -*-
"""
evaluate.py
------------------------------------------------------------
这个脚本回答一个业务问题："模型判断两张鼻纹照片是不是同一只狗，准不准？"

做法：
1. 从 val 数据集里，随机挑一堆"同一只狗的两张照片"（正样本对），
   和一堆"不同狗的两张照片"（负样本对）。
2. 用训练好的 backbone 分别算出每张图片的特征向量（支持TTA测试时增强）。
3. 计算每一对图片向量的"余弦相似度"（数值范围 -1 到 1，越接近 1 说明越像同一只狗）。
4. 画出 ROC 曲线、算出 AUC，并且帮你推荐一个"判断是否同一只狗"的相似度阈值。

运行方式：
    python evaluate.py --checkpoint checkpoints/best.pth --val_dir data/val

跑完之后你会看到类似这样的结果：
    AUC: 0.97
    推荐阈值: 0.62 (在该阈值下, 误识率(FAR)=0.001, 正确识别率(TAR)=0.93)

这两个指标是业务里最关心的：
    - FAR（误识率）：把两只不同的狗误判成同一只狗的概率，这个数值直接关系到
      "会不会被骗保/认错狗"，做保险/身份认证场景要重点压低它。
    - TAR（正确识别率，也叫召回率）：两张同一只狗的照片，模型正确认出来的概率，
      这个数值太低会导致真狗主人自己都验证不通过，体验很差。
"""

import argparse
import random
from itertools import combinations

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import numpy as np
from PIL import Image
from sklearn.metrics import roc_curve, auc
from torchvision.datasets import ImageFolder
from torch.utils.data import Dataset

from dataset import get_eval_transform
from model import NosePrintBackbone


class SimpleImageDataset(Dataset):
    """简单的图像数据集，返回原始PIL图像和标签"""
    def __init__(self, root):
        self.dataset = ImageFolder(root)
        self.classes = self.dataset.classes
        self.class_to_idx = self.dataset.class_to_idx

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]


def parse_args():
    parser = argparse.ArgumentParser(description="SnoutID - 评估脚本")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pth")
    parser.add_argument("--val_dir", type=str, default="../data/val")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--max_pairs", type=int, default=3000,
                         help="最多评估多少对样本，数据集大时不用全量枚举，采样这么多对就够了")
    parser.add_argument("--target_far", type=float, default=0.001,
                         help="业务期望的误识率，比如 0.001 表示千分之一")
    parser.add_argument("--use_tta", action="store_true", default=False,
                         help="是否使用测试时增强（TTA），可提高TAR")
    parser.add_argument("--tta_steps", type=int, default=5,
                         help="TTA增强步骤数（1=原图, 2=翻转, 3=亮度, 4=对比度, 5=组合）")
    return parser.parse_args()


@torch.no_grad()
def extract_all_embeddings_tta(backbone, dataset, device, use_tta=False, tta_steps=5):
    """
    使用TTA（测试时增强）提取embedding，多次预测取平均以提高精度。
    """
    backbone.eval()
    embeddings = []
    labels = []
    base_transform = get_eval_transform(224)

    tta_ops = [
        lambda x: x,
        lambda x: TF.hflip(x),
        lambda x: TF.adjust_brightness(x, brightness_factor=1.1),
        lambda x: TF.adjust_brightness(x, brightness_factor=0.9),
        lambda x: TF.adjust_contrast(x, contrast_factor=1.1),
    ]
    tta_ops = tta_ops[:tta_steps]

    if use_tta and tta_steps > 1:
        print(f"[TTA] 使用 {len(tta_ops)} 种增强方式进行测试时增强")

    for idx, (img, label) in enumerate(dataset):
        if use_tta and tta_steps > 1:
            all_embs = []
            for op_fn in tta_ops:
                tta_img = op_fn(img)
                tta_tensor = base_transform(tta_img).unsqueeze(0).to(device)
                emb = backbone(tta_tensor).cpu().numpy()[0]
                all_embs.append(emb)
            avg_emb = np.mean(all_embs, axis=0)
            avg_emb = avg_emb / (np.linalg.norm(avg_emb) + 1e-8)
            embeddings.append(avg_emb)
        else:
            img_tensor = base_transform(img).unsqueeze(0).to(device)
            emb = backbone(img_tensor).cpu().numpy()[0]
            embeddings.append(emb)
        labels.append(label)

        if (idx + 1) % 500 == 0:
            print(f"  已处理 {idx + 1}/{len(dataset)} 张图片")

    return np.array(embeddings), np.array(labels)


@torch.no_grad()
def extract_all_embeddings(backbone, dataset, device):
    """
    把整个数据集里每一张图片都算出对应的特征向量，存到内存里，
    后面配对比较时直接查表用，不用重复跑模型。
    """
    backbone.eval()
    embeddings = []
    labels = []
    for img, label in dataset:
        img = img.unsqueeze(0).to(device)
        emb = backbone(img).cpu().numpy()[0]
        embeddings.append(emb)
        labels.append(label)
    return np.array(embeddings), np.array(labels)


def build_pairs(labels, max_pairs):
    """
    构造正样本对（同一只狗）和负样本对（不同狗），数量尽量接近 1:1。
    """
    label_to_indices = {}
    for idx, label in enumerate(labels):
        label_to_indices.setdefault(label, []).append(idx)

    positive_pairs = []
    for label, indices in label_to_indices.items():
        if len(indices) >= 2:
            positive_pairs.extend(list(combinations(indices, 2)))

    random.shuffle(positive_pairs)
    positive_pairs = positive_pairs[: max_pairs // 2]

    negative_pairs = []
    all_labels = list(label_to_indices.keys())
    attempts = 0
    target_neg = len(positive_pairs)
    while len(negative_pairs) < target_neg and attempts < target_neg * 20:
        attempts += 1
        l1, l2 = random.sample(all_labels, 2)
        i1 = random.choice(label_to_indices[l1])
        i2 = random.choice(label_to_indices[l2])
        negative_pairs.append((i1, i2))

    print(f"[配对] 正样本对(同一只狗): {len(positive_pairs)} 组, "
          f"负样本对(不同狗): {len(negative_pairs)} 组")
    return positive_pairs, negative_pairs


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[环境] 使用设备: {device}")

    checkpoint = torch.load(args.checkpoint, map_location=device)
    backbone = NosePrintBackbone(
        embedding_dim=checkpoint["embedding_dim"],
        backbone_name=checkpoint["backbone_name"],
        pretrained=False,
    )
    backbone.load_state_dict(checkpoint["backbone"])
    backbone.to(device)

    if args.use_tta:
        dataset = SimpleImageDataset(args.val_dir)
        print(f"[数据] 验证集共 {len(dataset)} 张图片，{len(dataset.classes)} 只狗")
        print("[特征提取] 使用TTA（测试时增强）提高embedding质量...")
        embeddings, labels = extract_all_embeddings_tta(
            backbone, dataset, device,
            use_tta=args.use_tta, tta_steps=args.tta_steps
        )
    else:
        dataset = ImageFolder(args.val_dir, transform=get_eval_transform(args.img_size))
        print(f"[数据] 验证集共 {len(dataset)} 张图片，{len(dataset.classes)} 只狗")
        print("[特征提取] 使用标准模式提取embedding...")
        embeddings, labels = extract_all_embeddings(backbone, dataset, device)

    positive_pairs, negative_pairs = build_pairs(labels, args.max_pairs)

    scores = []
    ground_truth = []

    for i, j in positive_pairs:
        scores.append(cosine_similarity(embeddings[i], embeddings[j]))
        ground_truth.append(1)
    for i, j in negative_pairs:
        scores.append(cosine_similarity(embeddings[i], embeddings[j]))
        ground_truth.append(0)

    scores = np.array(scores)
    ground_truth = np.array(ground_truth)

    fpr, tpr, thresholds = roc_curve(ground_truth, scores)
    roc_auc = auc(fpr, tpr)

    idx = np.argmin(np.abs(fpr - args.target_far))
    recommended_threshold = thresholds[idx]
    achieved_far = fpr[idx]
    achieved_tar = tpr[idx]

    print("\n================ 评估结果 ================")
    print(f"TTA增强: {'启用' if args.use_tta else '禁用'}")
    print(f"AUC（越接近 1 越好）: {roc_auc:.4f}")
    print(f"在目标误识率 FAR≈{args.target_far} 附近：")
    print(f"  推荐相似度阈值: {recommended_threshold:.4f}")
    print(f"  实际误识率 FAR: {achieved_far:.4f}  （不同狗被误判成同一只狗的概率）")
    print(f"  实际正确识别率 TAR: {achieved_tar:.4f}  （同一只狗被正确认出的概率）")
    print("=============================================")
    print("\n[说明] 把上面这个『推荐相似度阈值』填到 inference.py 里，"
          "或者填到后端识别调度服务的配置中，作为『判断是否同一只狗』的业务阈值。")


if __name__ == "__main__":
    main()
