# -*- coding: utf-8 -*-
"""
train_stage2.py
------------------------------------------------------------
两阶段训练的第二阶段：用 Triplet Loss 微调 Backbone。

第一阶段（train.py）：用 ArcFace 做分类训练，让模型学会"认识"每只狗。
第二阶段（本脚本）：冻结分类头，用 Triplet Loss 直接优化 embedding 空间，
让同类狗的embedding更近、异类狗的embedding更远，从而提升TAR。

使用方式：
    # 先用ArcFace训练出初始模型
    python train.py --backbone resnet50 --img_size 320 --batch_size 64 --epochs 50

    # 再用Triplet Loss微调
    python train_stage2.py --checkpoint checkpoints/last.pth --epochs 30
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset import build_dataloaders, get_eval_transform
from model import NosePrintBackbone
from triplet_loss import TripletLoss, ContrastiveLoss


def parse_args():
    parser = argparse.ArgumentParser(description="SnoutID - 第二阶段训练（Triplet Loss微调）")
    parser.add_argument("--checkpoint", type=str, required=True,
                         help="第一阶段训练得到的checkpoint路径")
    parser.add_argument("--train_dir", type=str, default="../data/train")
    parser.add_argument("--val_dir", type=str, default="../data/val")
    parser.add_argument("--img_size", type=int, default=320)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--embedding_dim", type=int, default=1024)
    parser.add_argument("--backbone", type=str, default="resnet50",
                         choices=["mobilenet_v3_small", "resnet50"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-4,
                         help="第二阶段学习率要小一些，因为是微调")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--save_dir", type=str, default="checkpoints_stage2")
    parser.add_argument("--loss_type", type=str, default="triplet",
                         choices=["triplet", "contrastive"],
                         help="使用Triplet Loss还是Contrastive Loss")
    parser.add_argument("--margin", type=float, default=0.5,
                         help="Triplet Loss的margin参数")
    parser.add_argument("--freeze_backbone", action="store_true",
                         help="是否冻结backbone只训练embedding层")
    return parser.parse_args()


def train_one_epoch_triplet(backbone, loader, optimizer, criterion, device, epoch):
    """使用Triplet/Contrastive Loss训练一个epoch"""
    backbone.train()
    total_loss = 0.0
    num_batches = 0

    for step, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)

        embeddings = backbone(images)
        loss = criterion(embeddings, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if step % 20 == 0:
            print(f"  [epoch {epoch}] step {step}/{len(loader)} loss={loss.item():.4f}")

    avg_loss = total_loss / num_batches
    print(f"[epoch {epoch}] 平均 Triplet Loss={avg_loss:.4f}")
    return avg_loss


@torch.no_grad()
def validate_embeddings(backbone, val_loader, device):
    """验证embedding质量：计算batch内的平均类内距离和类间距离"""
    backbone.eval()
    all_embeddings = []
    all_labels = []

    for images, labels in val_loader:
        images = images.to(device)
        embeddings = backbone(images)
        all_embeddings.append(embeddings.cpu())
        all_labels.extend(labels.cpu().tolist())

    all_embeddings = torch.cat(all_embeddings, dim=0)
    all_labels = torch.tensor(all_labels)

    unique_labels = torch.unique(all_labels)
    intra_dist = 0.0
    inter_dist = 0.0
    intra_count = 0
    inter_count = 0

    for label in unique_labels:
        mask = (all_labels == label)
        class_emb = all_embeddings[mask]
        if len(class_emb) >= 2:
            for i in range(len(class_emb)):
                for j in range(i + 1, len(class_emb)):
                    dist = 1.0 - torch.sum(class_emb[i] * class_emb[j])
                    intra_dist += dist.item()
                    intra_count += 1

    for i in range(min(100, len(all_embeddings))):
        for j in range(i + 1, min(i + 10, len(all_embeddings))):
            if all_labels[i] != all_labels[j]:
                dist = 1.0 - torch.sum(all_embeddings[i] * all_embeddings[j])
                inter_dist += dist.item()
                inter_count += 1

    avg_intra = intra_dist / intra_count if intra_count > 0 else 0
    avg_inter = inter_dist / inter_count if inter_count > 0 else 0
    separation = avg_inter - avg_intra

    print(f"[验证] 类内平均距离={avg_intra:.4f}, 类间平均距离={avg_inter:.4f}, 分离度={separation:.4f}")
    return separation


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[环境] 使用设备: {device}")

    os.makedirs(args.save_dir, exist_ok=True)

    print(f"[加载] 从 {args.checkpoint} 加载第一阶段模型")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    backbone = NosePrintBackbone(
        embedding_dim=checkpoint.get("embedding_dim", args.embedding_dim),
        backbone_name=checkpoint.get("backbone_name", args.backbone),
        pretrained=False,
    )
    backbone.load_state_dict(checkpoint["backbone"])
    backbone.to(device)
    print(f"[模型] 加载完成，backbone: {checkpoint.get('backbone_name')}, embedding_dim: {checkpoint.get('embedding_dim')}")

    if args.freeze_backbone:
        print("[冻结] 冻结backbone特征提取层，只训练embedding层")
        for param in backbone.feature_extractor.parameters():
            param.requires_grad = False
    else:
        print("[微调] 全部层参与训练，使用较小学习率")

    train_loader, val_loader, num_classes = build_dataloaders(
        args.train_dir, args.val_dir, img_size=args.img_size,
        batch_size=args.batch_size, num_workers=args.num_workers,
    )

    if args.loss_type == "triplet":
        criterion = TripletLoss(margin=args.margin)
        print(f"[损失] 使用 Triplet Loss, margin={args.margin}")
    else:
        criterion = ContrastiveLoss(margin=args.margin)
        print(f"[损失] 使用 Contrastive Loss, margin={args.margin}")

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, backbone.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_separation = -1.0

    for epoch in range(1, args.epochs + 1):
        current_lr = optimizer.param_groups[0]['lr']
        print(f"\n===== Stage2 Epoch {epoch}/{args.epochs} (lr={current_lr:.6f}) =====")

        train_one_epoch_triplet(backbone, train_loader, optimizer, criterion, device, epoch)
        separation = validate_embeddings(backbone, val_loader, device)
        scheduler.step()

        save_checkpoint = {
            "epoch": epoch,
            "backbone": backbone.state_dict(),
            "num_classes": num_classes,
            "embedding_dim": checkpoint.get("embedding_dim", args.embedding_dim),
            "backbone_name": checkpoint.get("backbone_name", args.backbone),
            "stage": 2,
            "loss_type": args.loss_type,
        }
        torch.save(save_checkpoint, os.path.join(args.save_dir, "last.pth"))

        if separation > best_separation:
            best_separation = separation
            torch.save(save_checkpoint, os.path.join(args.save_dir, "best.pth"))
            print(f"[保存] 分离度 {separation:.4f} 为历史最佳，已保存")

    print("\n第二阶段训练结束。")
    print(f"最新权重: {os.path.join(args.save_dir, 'last.pth')}")
    print(f"历史最佳权重: {os.path.join(args.save_dir, 'best.pth')}")
    print("下一步：运行 evaluate.py 用 best.pth 评估最终效果。")


if __name__ == "__main__":
    main()