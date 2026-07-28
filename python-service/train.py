# -*- coding: utf-8 -*-
"""
train.py
------------------------------------------------------------
训练入口脚本。直接在命令行运行：

    python train.py --train_dir data/train --val_dir data/val

就会开始训练，训练过程中的日志会打印在终端，
每个 epoch 结束后会把模型存到 checkpoints/ 文件夹里。

如果你只想先跑通流程看看有没有报错，可以加上 --epochs 1 --batch_size 8
先跑一轮小的，确认没问题之后再正式训练。
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from dataset import build_dataloaders
from model import build_model, build_circle_loss_head
import torch.nn.functional as F


def parse_args():
    parser = argparse.ArgumentParser(description="SnoutID - 训练脚本")
    parser.add_argument("--train_dir", type=str, default="../data/train",
                         help="训练集文件夹路径，结构见 dataset.py 里的说明")
    parser.add_argument("--val_dir", type=str, default="../data/val",
                         help="验证集文件夹路径")
    parser.add_argument("--img_size", type=int, default=320)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--embedding_dim", type=int, default=1024)
    parser.add_argument("--backbone", type=str, default="resnet50",
                         choices=["mobilenet_v3_small", "resnet50"])
    parser.add_argument("--loss_type", type=str, default="arcface",
                         choices=["arcface", "circle"],
                         help="分类损失函数类型")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    parser.add_argument("--resume", type=str, default="",
                         help="如果要从某个 checkpoint 继续训练，填路径，比如 checkpoints/epoch_10.pth")
    parser.add_argument("--warmup_epochs", type=int, default=5,
                         help="学习率预热轮数")
    parser.add_argument("--arc_s", type=float, default=20.0,
                         help="ArcFace的缩放系数s")
    parser.add_argument("--arc_m", type=float, default=0.2,
                         help="ArcFace的角度间隔margin")
    return parser.parse_args()


def train_one_epoch(backbone, arc_head, loader, optimizer, criterion, device, epoch):
    backbone.train()
    arc_head.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for step, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)

        embeddings = backbone(images)
        logits = arc_head(embeddings, labels)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if step % 20 == 0:
            print(f"  [epoch {epoch}] step {step}/{len(loader)} "
                  f"loss={loss.item():.4f} 当前批次准确率={((preds == labels).float().mean().item()):.3f}")

    avg_loss = total_loss / total
    avg_acc = correct / total
    print(f"[epoch {epoch}] 训练集平均 loss={avg_loss:.4f}, 平均分类准确率={avg_acc:.4f}")
    return avg_loss, avg_acc


@torch.no_grad()
def validate(backbone, arc_head, loader, criterion, device):
    """
    注意：这里的"验证"只是用分类准确率粗略看一下训练是否正常收敛，
    不是最终业务指标。真正评估"识别新狗准确率"的逻辑在 evaluate.py 里，
    那里做的是"1:1 比对是否同一只狗"，更贴近实际业务场景。
    """
    backbone.eval()
    arc_head.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        embeddings = backbone(images)
        logits = arc_head(embeddings, labels)
        loss = criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    avg_acc = correct / total
    print(f"[验证] 平均 loss={avg_loss:.4f}, 平均分类准确率={avg_acc:.4f}")
    return avg_loss, avg_acc


def train_one_epoch_circle(backbone, circle_head, loader, optimizer, device, epoch):
    """使用Circle Loss训练一个epoch"""
    backbone.train()
    circle_head.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for step, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)

        embeddings = backbone(images)
        logits = circle_head(embeddings, labels)
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        if step % 20 == 0:
            print(f"  [epoch {epoch}] step {step}/{len(loader)} "
                  f"loss={loss.item():.4f} 准确率={((preds == labels).float().mean().item()):.3f}")

    avg_loss = total_loss / total
    avg_acc = correct / total
    print(f"[epoch {epoch}] 训练集平均 loss={avg_loss:.4f}, 平均分类准确率={avg_acc:.4f}")
    return avg_loss, avg_acc


@torch.no_grad()
def validate_circle(backbone, circle_head, loader, device):
    """使用Circle Loss验证"""
    backbone.eval()
    circle_head.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        embeddings = backbone(images)
        logits = circle_head(embeddings, labels)
        loss = F.cross_entropy(logits, labels)

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    avg_acc = correct / total
    print(f"[验证] 平均 loss={avg_loss:.4f}, 平均分类准确率={avg_acc:.4f}")
    return avg_loss, avg_acc


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[环境] 使用设备: {device}")
    if device.type == "cpu":
        print("[提示] 没检测到 GPU，会用 CPU 训练，速度会非常慢，建议先用小数据集/小 epoch 测试流程。")

    os.makedirs(args.save_dir, exist_ok=True)

    train_loader, val_loader, num_classes = build_dataloaders(
        args.train_dir, args.val_dir, img_size=args.img_size,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )

    if args.loss_type == "circle":
        backbone, _ = build_model(
            num_classes=num_classes, embedding_dim=args.embedding_dim,
            backbone_name=args.backbone, pretrained=True,
        )
        circle_head = build_circle_loss_head(
            num_classes=num_classes, embedding_dim=args.embedding_dim, s=64.0, m=0.4
        )
        backbone.to(device)
        circle_head.to(device)
        print(f"[模型] Embedding维度: {args.embedding_dim}, 使用 Circle Loss")
    else:
        backbone, arc_head = build_model(
            num_classes=num_classes, embedding_dim=args.embedding_dim,
            backbone_name=args.backbone, pretrained=True,
            arc_s=args.arc_s, arc_m=args.arc_m,
        )
        backbone.to(device)
        arc_head.to(device)
        print(f"[模型] Embedding维度: {args.embedding_dim}, ArcFace s={args.arc_s}, m={args.arc_m}")

    start_epoch = 1
    if args.resume:
        print(f"[恢复训练] 从 {args.resume} 加载权重")
        checkpoint = torch.load(args.resume, map_location=device)
        backbone.load_state_dict(checkpoint["backbone"])
        if args.loss_type == "arcface" and "arc_head" in checkpoint:
            arc_head.load_state_dict(checkpoint["arc_head"])
        start_epoch = checkpoint.get("epoch", 0) + 1

    criterion = nn.CrossEntropyLoss()
    if args.loss_type == "circle":
        optimizer = AdamW(
            list(backbone.parameters()) + list(circle_head.parameters()),
            lr=args.lr, weight_decay=args.weight_decay,
        )
    else:
        optimizer = AdamW(
            list(backbone.parameters()) + list(arc_head.parameters()),
            lr=args.lr, weight_decay=args.weight_decay,
        )

    total_epochs = args.epochs
    warmup_epochs = args.warmup_epochs
    if start_epoch <= warmup_epochs:
        warmup_scheduler = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
        cosine_epochs = total_epochs - warmup_epochs
        cosine_scheduler = CosineAnnealingLR(optimizer, T_max=cosine_epochs)
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs],
        )
        print(f"[调度] 使用 {warmup_epochs} epoch warmup + {cosine_epochs} epoch cosine annealing")
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=total_epochs - start_epochs + 1)
        print(f"[调度] 使用 cosine annealing (剩余 {total_epochs - start_epochs + 1} epochs)")

    best_val_acc = 0.0

    for epoch in range(start_epoch, total_epochs + 1):
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n===== Epoch {epoch}/{total_epochs} (lr={current_lr:.6f}) =====")

        if args.loss_type == "circle":
            train_one_epoch_circle(backbone, circle_head, train_loader, optimizer, device, epoch)
            _, val_acc = validate_circle(backbone, circle_head, val_loader, device)
        else:
            train_one_epoch(backbone, arc_head, train_loader, optimizer, criterion, device, epoch)
            _, val_acc = validate(backbone, arc_head, val_loader, criterion, device)

        scheduler.step()

        checkpoint = {
            "epoch": epoch,
            "backbone": backbone.state_dict(),
            "num_classes": num_classes,
            "embedding_dim": args.embedding_dim,
            "backbone_name": args.backbone,
            "loss_type": args.loss_type,
        }
        if args.loss_type == "arcface":
            checkpoint["arc_head"] = arc_head.state_dict()
            checkpoint["arc_s"] = args.arc_s
            checkpoint["arc_m"] = args.arc_m
        else:
            checkpoint["circle_head"] = circle_head.state_dict()

        torch.save(checkpoint, os.path.join(args.save_dir, "last.pth"))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(checkpoint, os.path.join(args.save_dir, "best.pth"))
            print(f"[保存] 当前验证准确率 {val_acc:.4f} 为历史最佳，已保存")

    print("\n训练结束。")
    print(f"最新权重: {os.path.join(args.save_dir, 'last.pth')}")
    print(f"历史最佳权重: {os.path.join(args.save_dir, 'best.pth')}")
    print("下一步：运行 evaluate.py 用 best.pth 做真正的『是否同一只狗』比对评估。")


if __name__ == "__main__":
    main()
