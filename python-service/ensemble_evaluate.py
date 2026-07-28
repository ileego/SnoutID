# -*- coding: utf-8 -*-
"""
ensemble_evaluate.py
------------------------------------------------------------
多模型Ensemble评估脚本。

使用多个不同的checkpoint（不同backbone或不同训练策略），
将它们的embedding拼接起来，做更准确的1:1比对。

使用方式：
    python ensemble_evaluate.py 
        --checkpoints checkpoints/best.pth checkpoints_stage2/best.pth
        --val_dir data/val
"""

import argparse
import random
from itertools import combinations

import torch
import numpy as np
from sklearn.metrics import roc_curve, auc
from torchvision.datasets import ImageFolder

from dataset import get_eval_transform
from model import NosePrintBackbone


def parse_args():
    parser = argparse.ArgumentParser(description="SnoutID - 多模型Ensemble评估")
    parser.add_argument("--checkpoints", nargs="+", required=True,
                         help="多个checkpoint路径，空格分隔")
    parser.add_argument("--val_dir", type=str, default="../data/val")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--max_pairs", type=int, default=3000)
    parser.add_argument("--target_far", type=float, default=0.001)
    return parser.parse_args()


def load_models(checkpoint_paths, device):
    """加载多个模型"""
    models = []
    for path in checkpoint_paths:
        checkpoint = torch.load(path, map_location=device)
        backbone = NosePrintBackbone(
            embedding_dim=checkpoint["embedding_dim"],
            backbone_name=checkpoint["backbone_name"],
            pretrained=False,
        )
        backbone.load_state_dict(checkpoint["backbone"])
        backbone.to(device)
        backbone.eval()
        models.append(backbone)
        print(f"[加载] {path}: backbone={checkpoint['backbone_name']}, "
              f"embedding_dim={checkpoint['embedding_dim']}")
    return models


@torch.no_grad()
def extract_ensemble_embeddings(models, dataset, device):
    """提取Ensemble后的embedding（拼接所有模型的embedding）"""
    embeddings = []
    labels = []

    for idx, (img, label) in enumerate(dataset):
        if (idx + 1) % 500 == 0:
            print(f"  已处理 {idx + 1}/{len(dataset)} 张图片")

        all_embs = []
        img_tensor = img.unsqueeze(0).to(device)

        for model in models:
            emb = model(img_tensor).cpu().numpy()[0]
            all_embs.append(emb)

        combined_emb = np.concatenate(all_embs)
        combined_emb = combined_emb / (np.linalg.norm(combined_emb) + 1e-8)
        embeddings.append(combined_emb)
        labels.append(label)

    return np.array(embeddings), np.array(labels)


def build_pairs(labels, max_pairs):
    """构造正负样本对"""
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

    print(f"[配对] 正样本对: {len(positive_pairs)}, 负样本对: {len(negative_pairs)}")
    return positive_pairs, negative_pairs


def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[环境] 使用设备: {device}")

    models = load_models(args.checkpoints, device)

    dataset = ImageFolder(args.val_dir, transform=get_eval_transform(args.img_size))
    print(f"[数据] 验证集共 {len(dataset)} 张图片，{len(dataset.classes)} 只狗")

    print("[特征提取] 提取Ensemble embeddings...")
    embeddings, labels = extract_ensemble_embeddings(models, dataset, device)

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

    print("\n================ Ensemble评估结果 ================")
    print(f"使用模型数: {len(models)}")
    print(f"AUC: {roc_auc:.4f}")
    print(f"在目标误识率 FAR≈{args.target_far} 附近：")
    print(f"  推荐相似度阈值: {recommended_threshold:.4f}")
    print(f"  实际误识率 FAR: {achieved_far:.4f}")
    print(f"  实际正确识别率 TAR: {achieved_tar:.4f}")
    print("================================================")


if __name__ == "__main__":
    main()