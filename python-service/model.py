# -*- coding: utf-8 -*-
"""
model.py
------------------------------------------------------------
这个文件定义"模型长什么样"。整个系统由两部分组成：

1. Backbone（骨干网络）
   —— 输入一张鼻纹图片，输出一个"特征向量"（比如 512 个数字）。
   —— 你可以把这个向量理解为"这只狗鼻纹的数字身份证"。
   —— 同一只狗不同照片得到的向量应该很接近，不同狗的向量应该差很远。

2. ArcMarginProduct（ArcFace 分类头，只在"训练阶段"用得到）
   —— 训练时，我们让模型做一个"选择题"：给你一个特征向量，
      猜这是训练集里的哪一只狗（比如第 001 号还是第 002 号）。
   —— ArcFace 相比普通的分类做法，会故意"拉大"正确答案和错误答案之间的
      分数差距（加了一个角度上的 margin，margin 就是"安全间隔"的意思），
      这样逼着模型学出来的特征向量，同类挨得更近、不同类分得更开。
   —— 上线做识别时，我们只用 Backbone 输出向量，不再用这个分类头
      （因为线上遇到的都是训练时没见过的新狗，没法"选择题"了，
      只能比向量距离）。

你不需要推导公式，只需要知道：ArcFace 是"人脸识别"领域最常用、效果最稳定
的训练技巧之一，直接照搬到"狗鼻纹识别"上是业内的标准做法。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class NosePrintBackbone(nn.Module):
    """
    骨干网络：输入图片 -> 输出定长的特征向量（embedding）。

    默认用 MobileNetV3-Small：体积小、推理快，适合先跑通流程、
    未来也方便部署到手机端。如果你后面发现精度不够，
    可以把 backbone_name 换成 'resnet50' 追求更高精度（但更慢、更耗资源）。
    """

    def __init__(self, embedding_dim: int = 512, backbone_name: str = "mobilenet_v3_small",
                 pretrained: bool = True):
        super().__init__()

        if backbone_name == "mobilenet_v3_small":
            net = models.mobilenet_v3_small(
                weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            )
            in_features = net.classifier[0].in_features
            net.classifier = nn.Identity()  # 去掉原来的分类层，我们自己接一层
            self.feature_extractor = net
        elif backbone_name == "resnet50":
            net = models.resnet50(
                weights=models.ResNet50_Weights.DEFAULT if pretrained else None
            )
            in_features = net.fc.in_features
            net.fc = nn.Identity()
            self.feature_extractor = net
        else:
            raise ValueError(f"暂不支持的 backbone: {backbone_name}")

        # 把骨干网络输出的特征，映射成我们想要的 embedding_dim 维向量
        self.embedding_layer = nn.Sequential(
            nn.Linear(in_features, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, x):
        feat = self.feature_extractor(x)
        embedding = self.embedding_layer(feat)
        # L2 归一化：把向量长度统一变成 1，这样后面比较"方向"（余弦相似度）才有意义
        embedding = F.normalize(embedding, p=2, dim=1)
        return embedding


class ArcMarginProduct(nn.Module):
    """
    ArcFace 分类头，只在训练时使用。

    参数说明（照抄业内常用默认值即可，不用自己调）：
        s: 缩放系数，让 softmax 的输出分布更"陡峭"，一般取 30
        m: 角度间隔（margin），一般取 0.5，值越大训练难度越高、
           但学出来的特征区分度也可能越好
    """

    def __init__(self, embedding_dim: int, num_classes: int, s: float = 30.0, m: float = 0.5):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embedding, labels):
        # 分类头的权重也做归一化，配合 embedding 的归一化，
        # 这样点积结果就等于两者夹角的余弦值 cos(theta)
        cosine = F.linear(F.normalize(embedding), F.normalize(self.weight))
        sine = torch.sqrt((1.0 - torch.clamp(cosine ** 2, 0, 1)))
        phi = cosine * self.cos_m - sine * self.sin_m  # cos(theta + m)
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)  # 数值稳定性处理

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

        # 只对"正确类别"那一维加上 margin，其余维度保持不变
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s
        return output


class CircleLoss(nn.Module):
    """
    Circle Loss: 自适应地为每个样本分配优化强度
    对容易分类的样本使用小的gamma，对困难样本使用大的gamma
    """
    def __init__(self, embedding_dim: int, num_classes: int, s: float = 64.0, m: float = 0.4):
        super().__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embedding, labels):
        cosine = F.linear(F.normalize(embedding), F.normalize(self.weight))
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)
        
        positive = cosine * one_hot
        negative = cosine * (1 - one_hot)
        
        delta_p = 1 - self.m
        delta_n = self.m
        
        alpha_p = torch.clamp(delta_p - positive.detach(), min=0)
        alpha_n = torch.clamp(negative.detach() - delta_n, min=0)
        
        logit_p = -self.s * alpha_p * (positive - delta_p)
        logit_n = self.s * alpha_n * (negative - delta_n)
        
        logits = logit_p + logit_n
        return logits


def build_model(num_classes: int, embedding_dim: int = 512,
                 backbone_name: str = "mobilenet_v3_small", pretrained: bool = True,
                 arc_s: float = 20.0, arc_m: float = 0.2):
    """一次性构建 backbone + ArcFace 分类头，方便 train.py 直接调用。"""
    backbone = NosePrintBackbone(embedding_dim=embedding_dim,
                                  backbone_name=backbone_name,
                                  pretrained=pretrained)
    arc_head = ArcMarginProduct(embedding_dim=embedding_dim, num_classes=num_classes, s=arc_s, m=arc_m)
    return backbone, arc_head


def build_circle_loss_head(num_classes: int, embedding_dim: int, s: float = 64.0, m: float = 0.4):
    """构建Circle Loss分类头"""
    return CircleLoss(embedding_dim=embedding_dim, num_classes=num_classes, s=s, m=m)
