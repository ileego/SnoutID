# -*- coding: utf-8 -*-
"""
inference_server.py - SnoutID 犬类鼻纹识别推理微服务
------------------------------------------------------------

本服务是 SnoutID 系统的"大脑"，负责加载深度学习模型并执行推理。
Go Fiber API 服务会将前端的请求转发到此服务进行实际的模型计算。

架构位置：
    前端 (HTML)  →  SnoutID API (Go Fiber)  →  【本服务】  →  深度学习模型 (PyTorch)

提供的 HTTP API：
    GET  /health      - 健康检查，返回当前设备和已加载的模型
    POST /embedding   - 提取单张图片的特征向量（embedding）
    POST /compare     - 比对两张图片是否为同一只狗

支持的模型：
    - resnet50: ResNet50，50层卷积神经网络，精度高但速度稍慢
    - mobilenet: MobileNetV3-Small，轻量级模型，速度快

运行方式：
    python inference_server.py --host 0.0.0.0 --port 8000

默认监听 8000 端口，等待 Go 后端的请求。
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from flask import Flask, request, jsonify
from flask_cors import CORS

# ==================== 路径配置 ====================

# BASE_DIR 指向 python-service 目录
# dataset.py 和 model.py 与本文件在同一目录下
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

from dataset import get_eval_transform  # 图片预处理变换
from model import NosePrintBackbone     # 模型骨干网络

# ==================== 全局变量 ====================

app = Flask(__name__)
CORS(app)  # 允许跨域请求

# MODELS 字典存储已加载的模型实例
# 键为模型名称（如 "resnet50", "mobilenet"），值为模型对象
MODELS = {}

# 计算设备：优先使用 GPU (CUDA)，不可用时回退到 CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 图片输入尺寸（模型训练时使用的尺寸）
IMG_SIZE = 224

# 默认相似度阈值：当相似度 >= 此值时判定为"同一只狗"
# 该值基于评估结果（FAR≈0.001时的最优阈值）
DEFAULT_THRESHOLD = 0.36


# ==================== 命令行参数解析 ====================

def parse_args():
    """
    解析命令行参数

    支持的参数：
        --host:       服务监听地址，默认 0.0.0.0（监听所有网卡）
        --port:       服务监听端口，默认 8000
        --resnet50:   ResNet50 模型 checkpoint 文件路径
        --mobilenet:  MobileNet 模型 checkpoint 文件路径
        --img_size:   图片输入尺寸，默认 224

    返回：
        argparse.Namespace: 解析后的参数对象
    """
    parser = argparse.ArgumentParser(description="狗鼻纹识别推理服务")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--resnet50", type=str, default="../checkpoints/last.pth",
                        help="ResNet50 模型路径")
    parser.add_argument("--mobilenet", type=str, default="../checkpoints_mobilenet/last.pth",
                        help="MobileNet 模型路径")
    parser.add_argument("--img_size", type=int, default=224)
    return parser.parse_args()


# ==================== 模型加载 ====================

def load_model(checkpoint_path):
    """
    从 checkpoint 文件加载模型

    该函数执行以下步骤：
        1. 检查 checkpoint 文件是否存在
        2. 加载 checkpoint 数据
        3. 根据 checkpoint 中的配置构建模型结构
        4. 加载模型权重
        5. 将模型移到指定设备（GPU/CPU）
        6. 设置为评估模式（关闭 Dropout 等）

    参数：
        checkpoint_path (str): checkpoint 文件路径 (.pth 文件)

    返回：
        NosePrintBackbone 或 None: 加载成功返回模型实例，失败返回 None
    """
    if not os.path.exists(checkpoint_path):
        print(f"[警告] 模型文件不存在: {checkpoint_path}")
        return None

    # 加载 checkpoint 数据
    # weights_only=False 确保可以加载包含模型结构的完整 checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)

    # 构建模型骨干网络
    # 根据 checkpoint 中保存的配置（embedding_dim, backbone_name）重建模型
    backbone = NosePrintBackbone(
        embedding_dim=checkpoint["embedding_dim"],
        backbone_name=checkpoint["backbone_name"],
        pretrained=False,  # 使用 checkpoint 中的权重，不加载预训练权重
    )

    # 加载模型权重
    backbone.load_state_dict(checkpoint["backbone"])

    # 将模型移到计算设备（GPU 或 CPU）
    backbone.to(DEVICE)

    # 设置为评估模式
    # 这会关闭 Dropout 层和 BatchNorm 的训练模式
    backbone.eval()

    print(f"[加载] {checkpoint_path} -> {checkpoint['backbone_name']}")
    return backbone


# ==================== 特征提取核心函数 ====================

def get_embedding(backbone, image_path):
    """
    使用模型提取单张图片的特征向量（embedding）

    这是整个推理流程的核心函数：
        1. 读取图片并转换为 RGB 格式
        2. 应用图像预处理变换（缩放、归一化等）
        3. 添加 batch 维度，移到计算设备
        4. 前向传播得到特征向量
        5. 对特征向量进行 L2 归一化（使其长度为 1）

    L2 归一化的作用：
        归一化后的特征向量可以直接用余弦相似度比较，
        等同于用内积比较，计算更快且数值更稳定。

    参数：
        backbone (NosePrintBackbone): 模型骨干网络
        image_path (str): 图片文件路径

    返回：
        list[float]: 归一化后的特征向量，维度为 embedding_dim（默认512）
    """
    from PIL import Image

    # 获取图片预处理变换（缩放、中心裁剪、归一化）
    transform = get_eval_transform(IMG_SIZE)

    # 读取图片并转换为 RGB（去除 alpha 通道）
    img = Image.open(image_path).convert("RGB")

    # 应用变换并添加 batch 维度
    # unsqueeze(0) 将 [C, H, W] 变为 [1, C, H, W]
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    # 使用 torch.no_grad() 禁用梯度计算，节省内存
    with torch.no_grad():
        # 前向传播：[1, 3, 224, 224] -> [1, 512]
        embedding = backbone(img_tensor).cpu().numpy()[0]

    # L2 归一化：将向量长度变为 1
    # 这样余弦相似度 = 内积 = dot(emb1, emb2)
    embedding = embedding / (np.linalg.norm(embedding) + 1e-8)

    # 转换为 Python list 以便 JSON 序列化
    return embedding.astype(float).tolist()


def cosine_similarity(emb1, emb2):
    """
    计算两个特征向量的余弦相似度

    余弦相似度公式：
        cos(θ) = (A · B) / (|A| * |B|)

    由于特征向量已经 L2 归一化，此公式简化为：
        cos(θ) = A · B （即两个向量的内积）

    相似度范围：
        -1: 完全相反
         0: 无相关性
         1: 完全相同

    在鼻纹识别场景中：
        相似度 > 阈值 → 判定为"同一只狗"
        相似度 < 阈值 → 判定为"不同的狗"

    参数：
        emb1 (list[float]): 第一张图片的特征向量
        emb2 (list[float]): 第二张图片的特征向量

    返回：
        float: 余弦相似度值，范围 [-1, 1]
    """
    emb1 = np.array(emb1)
    emb2 = np.array(emb2)

    # 由于已归一化，这里用标准公式以确保数值稳定
    # 1e-8 防止除零错误
    return float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-8))


# ==================== HTTP 接口处理函数 ====================

@app.route("/health", methods=["GET"])
def health():
    """
    健康检查接口

    功能：返回推理服务的当前状态信息，供 Go API 调用
    Go API 会定期调用此接口，检查推理服务是否正常

    返回 JSON：
        {
            "status": "ok",              // 服务状态
            "device": "cuda" 或 "cpu",   // 当前计算设备
            "models": ["resnet50", "mobilenet"],  // 已加载的模型列表
            "timestamp": "2024-07-28T15:00:00"    // 服务器时间
        }
    """
    return jsonify({
        "status": "ok",
        "device": str(DEVICE),
        "models": list(MODELS.keys()),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    })


def get_request_data():
    """
    兼容不同请求格式的参数获取函数

    Go API 服务有时会发送 JSON 请求，有时发送表单请求。
    此函数自动检测请求类型并正确解析参数。

    返回：
        dict: 解析后的请求参数字典
    """
    if request.is_json:
        return request.get_json()
    return request.form.to_dict()


@app.route("/embedding", methods=["POST"])
def embedding():
    """
    特征提取接口

    功能：接收图片路径，返回该图片的特征向量

    请求参数（通过 form-data 或 JSON）：
        - image_path (str): 图片文件的绝对路径（必填）
        - model (str): 模型名称，可选 "resnet50" 或 "mobilenet"，默认 "resnet50"

    返回 JSON：
        成功时：
        {
            "embedding": [0.123, -0.456, ...],  // 512维特征向量
            "dimension": 512,                     // 向量维度
            "model": "resnet50"                   // 使用的模型
        }

        失败时：
        {
            "error": "错误描述信息"
        }
    """
    # 获取请求参数
    data = get_request_data()
    image_path = data.get("image_path", "")
    model_name = data.get("model", "resnet50")

    # 参数校验
    if not image_path:
        return jsonify({"error": "缺少 image_path 参数"}), 400

    # 检查模型是否已加载
    if model_name not in MODELS or MODELS[model_name] is None:
        return jsonify({"error": f"模型 {model_name} 未加载"}), 500

    # 检查图片文件是否存在
    if not os.path.exists(image_path):
        return jsonify({"error": f"图片不存在: {image_path}"}), 404

    # 执行特征提取
    try:
        emb = get_embedding(MODELS[model_name], image_path)
        return jsonify({
            "embedding": emb,
            "dimension": len(emb),
            "model": model_name,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/compare", methods=["POST"])
def compare():
    """
    图片比对接口

    功能：接收两张图片的路径，判断它们是否为同一只狗

    处理流程：
        1. 接收两张图片的路径和配置参数
        2. 分别提取两张图片的特征向量
        3. 计算两个特征向量的余弦相似度
        4. 将相似度与阈值比较，得出最终判断

    请求参数（通过 form-data 或 JSON）：
        - image_path1 (str): 第一张图片的绝对路径（必填）
        - image_path2 (str): 第二张图片的绝对路径（必填）
        - threshold (float): 相似度阈值，默认 0.36
        - model (str): 模型名称，可选 "resnet50" 或 "mobilenet"，默认 "resnet50"

    返回 JSON：
        {
            "similarity": 0.9472,    // 相似度分数（-1到1，越接近1越相似）
            "threshold": 0.36,       // 使用的判断阈值
            "is_same": true,         // 判定结果：true=同一只狗，false=不同的狗
            "model": "resnet50",     // 使用的模型
            "embedding_dim": 512     // 特征向量维度
        }
    """
    # 获取请求参数
    data = get_request_data()
    image_path1 = data.get("image_path1", "")
    image_path2 = data.get("image_path2", "")
    threshold = float(data.get("threshold", DEFAULT_THRESHOLD))
    model_name = data.get("model", "resnet50")

    # 参数校验
    if not image_path1 or not image_path2:
        return jsonify({"error": "需要提供 image_path1 和 image_path2"}), 400

    # 检查模型是否已加载
    if model_name not in MODELS or MODELS[model_name] is None:
        return jsonify({"error": f"模型 {model_name} 未加载"}), 500

    # 检查图片文件是否存在
    if not os.path.exists(image_path1):
        return jsonify({"error": f"图片1不存在: {image_path1}"}), 404
    if not os.path.exists(image_path2):
        return jsonify({"error": f"图片2不存在: {image_path2}"}), 404

    # 执行比对
    try:
        # 步骤1：分别提取两张图片的特征向量
        emb1 = get_embedding(MODELS[model_name], image_path1)
        emb2 = get_embedding(MODELS[model_name], image_path2)

        # 步骤2：计算余弦相似度
        similarity = cosine_similarity(emb1, emb2)

        # 步骤3：与阈值比较，得出最终判断
        is_same = similarity >= threshold

        # 返回结果
        return jsonify({
            "similarity": round(similarity, 4),
            "threshold": threshold,
            "is_same": is_same,
            "model": model_name,
            "embedding_dim": len(emb1),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ==================== 启动入口 ====================

if __name__ == "__main__":
    # 解析命令行参数
    args = parse_args()
    IMG_SIZE = args.img_size

    # 打印启动信息
    print("=" * 50)
    print("  狗鼻纹识别 - 推理微服务")
    print("=" * 50)
    print(f"  设备: {DEVICE}")
    print(f"  图片尺寸: {IMG_SIZE}x{IMG_SIZE}")
    print("-" * 50)

    # 加载 ResNet50 模型
    resnet50 = load_model(args.resnet50)
    if resnet50 is not None:
        MODELS["resnet50"] = resnet50

    # 加载 MobileNet 模型
    mobilenet = load_model(args.mobilenet)
    if mobilenet is not None:
        MODELS["mobilenet"] = mobilenet

    # 检查是否至少有一个模型可用
    if not MODELS:
        print("[错误] 没有可用的模型，退出")
        sys.exit(1)

    # 打印就绪信息
    print("-" * 50)
    print(f"  已加载模型: {list(MODELS.keys())}")
    print(f"  默认阈值: {DEFAULT_THRESHOLD}")
    print(f"  服务地址: http://{args.host}:{args.port}")
    print("=" * 50)

    # 启动 Flask 服务
    # debug=False 在生产环境中避免性能问题
    app.run(host=args.host, port=args.port, debug=False)
