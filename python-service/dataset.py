# -*- coding: utf-8 -*-
"""
dataset.py
------------------------------------------------------------
这个文件负责"数据怎么读进来"。

你完全不需要理解深度学习原理，只需要理解一件事：
    我们把每一只狗当成一个"分类类别"来训练。

数据要求的文件夹结构（这是 PyTorch 官方 ImageFolder 的标准格式）：

    data/
      train/
        dog_0001/
          img_01.jpg
          img_02.jpg
        dog_0002/
          img_01.jpg
          img_02.jpg
        ...
      val/
        dog_0001/
          img_03.jpg
        dog_0002/
          img_03.jpg
        ...

也就是说：一个文件夹 = 一只狗的所有鼻纹照片。
文件夹名字随便取（比如狗的编号），但 train 和 val 里同一只狗要用同一个文件夹名。

train 文件夹里的狗，是用来"教模型认狗"的（模型会看到这些狗的多张照片）。
val 文件夹里最好放一部分「模型没在 train 里见过」的狗，用来检验模型对陌生狗的识别能力，
这样更接近真实上线后的效果（因为线上大部分都是模型没见过的新狗）。
"""

import torchvision.transforms as T
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader


def get_train_transform(img_size: int = 224):
    """
    训练时对图片做的"数据增强"。

    通俗理解：因为我们采集鼻纹照片时，角度、光线、狗狗的姿势都不可能每次一模一样，
    所以我们故意在训练时对图片做一些随机的旋转、裁剪、亮度变化，
    让模型"见多识广"，不会因为一点点角度差异就认错狗。
    """
    return T.Compose([
        T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        T.RandomRotation(degrees=20),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
        T.RandomErasing(p=0.2, scale=(0.02, 0.15)),
    ])


def get_eval_transform(img_size: int = 224):
    """
    验证/推理时用的图片预处理：不做随机增强，保证每次结果稳定可复现。
    """
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])


def build_dataloaders(train_dir: str, val_dir: str, img_size: int = 224,
                       batch_size: int = 64, num_workers: int = 4):
    """
    构建训练和验证用的 DataLoader。

    返回值：
        train_loader: 训练用，会不断打乱顺序、做数据增强
        val_loader:   验证用，不打乱、不做增强
        num_classes:  训练集里一共有多少只狗（= 多少个分类类别），
                      这个数字后面模型要用到
    """
    train_dataset = ImageFolder(train_dir, transform=get_train_transform(img_size))
    val_dataset = ImageFolder(val_dir, transform=get_eval_transform(img_size))

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
    )

    num_classes = len(train_dataset.classes)
    print(f"[数据集] 训练集共有 {num_classes} 只狗，"
          f"{len(train_dataset)} 张图片；验证集 {len(val_dataset)} 张图片。")

    return train_loader, val_loader, num_classes
