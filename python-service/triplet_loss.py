# -*- coding: utf-8 -*-
"""
triplet_loss.py
------------------------------------------------------------
Triplet Loss 实现，用于两阶段训练的第二阶段。

Triplet Loss 的目标：
    让"同一只狗"的图片embedding相互靠近，
    让"不同狗"的图片embedding相互远离。

公式：
    L = max(0, d(a, p) - d(a, n) + margin)

其中：
    a (anchor): 参考图片
    p (positive): 同一只狗的另一张图片
    n (negative): 不同狗的某张图片
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import random


class TripletLoss(nn.Module):
    def __init__(self, margin: float = 0.5):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings, labels):
        """
        计算一个batch内的Triplet Loss。

        参数：
            embeddings: (batch_size, embedding_dim) L2归一化后的特征向量
            labels:     (batch_size,) 每张图片的狗ID标签
        """
        batch_size = embeddings.size(0)
        loss = 0.0
        valid_triplets = 0

        for i in range(batch_size):
            anchor_emb = embeddings[i]
            anchor_label = labels[i]

            positive_mask = (labels == anchor_label)
            positive_mask[i] = False
            negative_mask = (labels != anchor_label)

            if positive_mask.sum() == 0 or negative_mask.sum() == 0:
                continue

            positive_embs = embeddings[positive_mask]
            negative_embs = embeddings[negative_mask]

            pos_idx = random.randint(0, len(positive_embs) - 1)
            pos_emb = positive_embs[pos_idx]

            neg_idx = random.randint(0, len(negative_embs) - 1)
            neg_emb = negative_embs[neg_idx]

            pos_dist = 1.0 - torch.sum(anchor_emb * pos_emb)
            neg_dist = 1.0 - torch.sum(anchor_emb * neg_emb)

            triplet_loss = F.relu(pos_dist - neg_dist + self.margin)
            loss += triplet_loss
            valid_triplets += 1

        if valid_triplets > 0:
            return loss / valid_triplets
        else:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)


class ContrastiveLoss(nn.Module):
    """Contrastive Loss: 基于pair的损失函数"""
    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin

    def forward(self, embeddings, labels):
        """
        计算Contrastive Loss。
        随机选取batch内的样本对。
        """
        batch_size = embeddings.size(0)
        loss = 0.0
        num_pairs = 0

        for i in range(batch_size):
            for j in range(i + 1, min(i + 8, batch_size)):
                emb1, emb2 = embeddings[i], embeddings[j]
                label1, label2 = labels[i], labels[j]

                distance = 1.0 - torch.sum(emb1 * emb2)

                if label1 == label2:
                    loss += distance ** 2
                else:
                    loss += F.relu(self.margin - distance) ** 2
                num_pairs += 1

        if num_pairs > 0:
            return loss / num_pairs
        else:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)