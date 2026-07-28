# 🐕 SnoutID - 犬类鼻纹身份识别系统

[![Python](https://img.shields.io/badge/Python-3.9+-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)](https://pytorch.org/)
[![Go](https://img.shields.io/badge/Go-1.26+-00ADD8)](https://go.dev/)
[![Fiber](https://img.shields.io/badge/Fiber-v2-green)](https://gofiber.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

**SnoutID** 是一个基于深度学习的犬类鼻纹身份识别系统，通过分析狗狗鼻纹（Nose Print）的唯一性特征，实现精准的 1:1 身份比对。

---

## 🌟 特性

- 🧠 **多模型支持** - ResNet50（高精度）+ MobileNetV3-Small（轻量快速）
- 🎯 **先进损失函数** - ArcFace / Circle Loss / Triplet Loss 三阶段训练
- 🚀 **高性能推理** - GPU 加速 + TTA 测试时增强
- 🌐 **Web API 服务** - Go Fiber 高性能 API + Python 推理微服务
- 📊 **可视化前端** - 拖拽上传、实时比对、结果展示
- 🔌 **ONNX 导出** - 支持导出为 ONNX 格式，便于部署

---

## 🏗️ 系统架构

```
┌──────────────┐    HTTP     ┌─────────────────┐    HTTP     ┌──────────────────┐    推理     ┌────────────┐
│  前端 Web UI  │ ─────────▶ │  Go Fiber API   │ ─────────▶ │ Python 推理服务   │ ─────────▶ │ 深度学习   │
│  (index.html) │            │   (main.go)     │            │(inference_server)│            │  模型      │
└──────────────┘            └─────────────────┘            └──────────────────┘            └────────────┘
```

**模块说明：**

| 模块 | 技术栈 | 说明 |
|------|--------|------|
| 前端 | HTML5 / CSS3 / JS | 用户交互界面，拖拽上传图片 |
| API 服务 | Go + Fiber v2 | 路由处理、文件上传、请求转发 |
| 推理服务 | Python + Flask | 模型加载、特征提取、相似度计算 |
| 深度学习 | PyTorch + CUDA | ResNet50 / MobileNet 特征提取 |

---

## 📁 项目结构

```
SnoutID/
├── python-service/           # Python 训练与推理服务
│   ├── train.py              # 训练入口脚本
│   ├── train_stage2.py       # 两阶段训练（Triplet Loss 微调）
│   ├── evaluate.py           # 模型评估脚本
│   ├── inference.py          # 单次推理脚本
│   ├── inference_server.py   # Python 推理微服务（Flask）
│   ├── export_onnx.py        # ONNX 模型导出
│   ├── ensemble_evaluate.py  # 多模型 Ensemble 评估
│   ├── dataset.py            # 数据加载与预处理
│   ├── model.py              # 模型定义（Backbone + Head）
│   ├── triplet_loss.py       # Triplet / Contrastive Loss
│   ├── requirements.txt      # Python 依赖
│   ├── models/               # ONNX 模型文件
│   │   ├── resnet50.onnx
│   │   └── mobilenet.onnx
│   └── checkpoints/          # 训练权重（.gitignore）
├── web-service/              # Go API 服务与前端
│   ├── main.go               # Go Fiber API 服务
│   ├── go.mod                # Go 模块依赖
│   ├── start.bat             # Windows 一键启动
│   ├── server.exe            # 编译产物（.gitignore）
│   ├── public/
│   │   ├── index.html        # 前端测试页面
│   │   └── architecture.html # 架构文档
│   └── uploads/              # 临时上传目录（.gitignore）
├── data/                     # 训练数据目录（.gitignore）
│   ├── train/                # 训练集
│   └── val/                  # 验证集
├── venv/                     # Python 虚拟环境（.gitignore）
├── .gitignore                # Git 忽略规则
└── README.md                 # 项目说明
```

---

## 🚀 快速开始

### 1. 环境准备

<details>
<summary><b>Python 环境</b></summary>

```bash
# 创建虚拟环境（项目根目录下执行）
python -m venv venv
# Windows 激活
venv\Scripts\activate
# Linux/Mac 激活
source venv/bin/activate

# 安装依赖
cd python-service
pip install -r requirements.txt

# 安装支持 CUDA 的 PyTorch（如有 GPU）
pip install torch==2.13.0+cu126 torchvision==0.26.0+cu126 --index-url https://download.pytorch.org/whl/cu126
```
</details>

<details>
<summary><b>Go 环境（仅 Web 服务需要）</b></summary>

```bash
cd web-service
go mod tidy
go build -o server.exe .
```
</details>

### 2. 准备数据

```bash
# 按如下结构组织数据
data/
├── train/
│   ├── dog_0001/      # 每只狗一个文件夹
│   │   ├── 001.jpg
│   │   ├── 002.jpg
│   │   └── ...
│   ├── dog_0002/
│   └── ...
└── val/
    ├── dog_0001/
    └── ...
```

> **要求：** 每只狗至少 2 张照片，建议 5-10 张不同角度/光线的照片。

### 3. 训练模型

```bash
# 进入 Python 服务目录
cd python-service

# 快速验证（1 epoch）
python train.py --train_dir ../data/train --val_dir ../data/val --epochs 1

# 正式训练 - ResNet50
python train.py \
    --train_dir ../data/train \
    --val_dir ../data/val \
    --backbone resnet50 \
    --img_size 320 \
    --batch_size 128 \
    --epochs 30 \
    --loss_type arcface

# 两阶段训练（第二阶段）
python train_stage2.py \
    --checkpoint checkpoints/best.pth \
    --train_dir ../data/train \
    --val_dir ../data/val \
    --loss_type triplet
```

### 4. 评估模型

```bash
cd python-service
python evaluate.py \
    --checkpoint checkpoints/best.pth \
    --val_dir ../data/val \
    --target_far 0.001
```

### 5. 启动 Web 服务

<details>
<summary><b>方式一：一键启动（Windows）</b></summary>

```bash
cd web-service
start.bat          # 传统批处理脚本
# 或
start.ps1          # PowerShell 脚本（推荐）
```
</details>

<details>
<summary><b>方式二：手动启动</b></summary>

```bash
# 终端 1：启动 Python 推理服务
cd python-service
python inference_server.py --port 8000

# 终端 2：启动 Go API 服务
cd web-service
go run main.go
# 或
server.exe
```
</details>

访问 http://localhost:8001 即可使用前端页面。

---

## 📡 API 接口

| 方法 | 端点 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查 |
| POST | `/api/embedding` | 提取特征向量 |
| POST | `/api/compare` | 路径比对图片 |
| POST | `/api/compare-upload` | 上传并比对图片 |
| GET | `/api/config` | 获取系统配置 |

**示例：图片比对**

```bash
curl -X POST http://localhost:8001/api/compare-upload \
  -F "image1=@dog1.jpg" \
  -F "image2=@dog2.jpg" \
  -F "threshold=0.36" \
  -F "model=resnet50"
```

**响应：**

```json
{
  "similarity": 0.9472,
  "threshold": 0.36,
  "is_same": true,
  "model": "resnet50",
  "embedding_dim": 512
}
```

---

## 📊 性能指标

| 模型 | AUC | TAR@FAR=0.001 | 推理时间 |
|------|-----|---------------|----------|
| ResNet50 + TTA | 0.9716 | - | ~50ms |
| MobileNetV3-Small | 0.9727 | - | ~10ms |
| Ensemble (Multi-model) | **0.9806** | **0.7568** | ~100ms |

---

## 📚 详细文档

- [架构与调用图](go-backend/public/architecture.html)
- [训练指南](#训练指南)
- [API 文档](#api-接口)

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

# 训练代码框架（详细文档）

以下为训练代码的详细使用说明，适用于希望深入了解训练流程的开发者。

---

## 0. 整体思路（先建立一个大概念）

1. 我们把"识别鼻纹"这件事，在训练阶段包装成一个"看图猜狗是几号"的选择题
   （比如训练集里有 500 只狗，就是从 500 个选项里选一个）。
2. 模型被逼着做对这道选择题的过程中，会自己学出一套"怎么从照片里提取出
   能区分不同狗的特征"的能力。
3. 上线识别新狗（模型没见过的狗）时，我们不再做选择题，
   而是把两张照片各自变成一个"特征向量"，比较这两个向量像不像，
   像的话就判断是同一只狗。

对应到代码：
- `dataset.py` —— 负责读图片
- `model.py` —— 负责"模型长什么样"（骨干网络 + 训练用的分类头）
- `train.py` —— 负责"怎么教模型"（训练循环）
- `evaluate.py` —— 负责"教得怎么样"（真实的比对准确率评估）
- `inference.py` —— 负责"实际拿来用"（给两张照片，判断是不是同一只狗）
- `export_onnx.py` —— 负责"交给后端部署"（转成后端能调用的格式）

---

## 1. 环境准备

建议用 Python 3.9+，先建一个虚拟环境（可选但推荐）：

```bash
python3 -m venv venv
source venv/bin/activate      # Windows 用 venv\Scripts\activate

pip install -r requirements.txt
```

如果你有 NVIDIA 显卡，装支持 CUDA 的 PyTorch 版本训练会快很多
（去 https://pytorch.org 官网按你的 CUDA 版本选择对应安装命令，
比 `requirements.txt` 里的默认版本优先安装）。没有 GPU 也能跑，
只是速度会慢很多，建议先用少量数据跑通流程再考虑要不要租云 GPU。

---

## 2. 准备数据

在项目里建这样的文件夹结构（文件夹名字可以自己起，但同一只狗在 train 和 val 里
要用同一个文件夹名）：

```
data/
  train/
    dog_0001/
      photo1.jpg
      photo2.jpg
      photo3.jpg
    dog_0002/
      photo1.jpg
      photo2.jpg
    ...
  val/
    dog_0001/
      photo4.jpg
    dog_0002/
      photo3.jpg
    ...
```

**几个关键要求：**

- 每只狗**至少要有 2 张照片**（因为 `evaluate.py` 需要"同一只狗的两张照片"来测试）。
  越多越好，理想情况每只狗有 5–10 张不同角度/光线的照片。
- `train` 里的狗，是给模型"练手"用的，数量越多越好，建议先跑通流程再考虑
  加到 500 只以上；起步阶段哪怕只有几十只狗也可以先跑通代码，看看流程对不对。
- `val` 里最好放一些 **train 里完全没出现过的狗**，这样测出来的效果才能反映
  模型认"陌生新狗"的真实能力（更贴近上线后的场景）。
- 图片格式支持常见的 jpg/png，不用提前裁剪对齐，代码里已经做了统一缩放。

如果你手头暂时没有真实数据，可以先去这个公开数据集下载一批狗鼻纹照片用来
跑通流程：PaddlePaddle AI Studio 上的犬鼻纹数据集（搜索"犬鼻纹"或"dog nose
print"能找到，约 6000 只狗、2 万张图片），下载后按上面的文件夹格式整理即可。

---

## 3. 开始训练

跑一个"确认流程没问题"的小实验（几分钟内应该能跑完一两轮）：

```bash
python train.py --train_dir data/train --val_dir data/val --epochs 1 --batch_size 8
```

如果没有报错、能看到类似下面的日志输出，说明流程是通的：

```
[数据集] 训练集共有 50 只狗，300 张图片；验证集 50 张图片。
===== Epoch 1/1 =====
  [epoch 1] step 0/37 loss=6.2145 当前批次准确率=0.000
  ...
[epoch 1] 训练集平均 loss=4.1023, 平均分类准确率=0.150
[验证] 平均 loss=3.9812, 平均分类准确率=0.180
```

流程确认没问题后，跑正式训练（数据多、epoch 多，建议放到有 GPU 的机器上跑）：

```bash
python train.py --train_dir data/train --val_dir data/val \
    --epochs 30 --batch_size 64 --backbone mobilenet_v3_small
```

训练过程中会不断把模型存到 `checkpoints/last.pth`（最新一次）和
`checkpoints/best.pth`（历史验证效果最好的一次）。**只需要关注 best.pth。**

训练慢/loss 不下降怎么办（先自查这几点）：
- 数据量太小（每只狗照片太少，或者狗的总数太少）
- 没用 GPU，epoch 数设太大导致要跑很久（先减少 epoch 数确认流程）
- 图片质量太差（糊、暗、看不清纹路），模型学不出有效特征

---

## 4. 评估效果（这一步最重要，别跳过）

`train.py` 里打印的"分类准确率"只是训练过程的参考指标，**不是最终业务指标**。
真正要看的是"1:1 判断是否同一只狗"的准确率，用这个脚本测：

```bash
python evaluate.py --checkpoint checkpoints/best.pth --val_dir data/val --target_far 0.001
```

会输出类似：

```
AUC（越接近 1 越好）: 0.9421
在目标误识率 FAR≈0.001 附近：
  推荐相似度阈值: 0.6231
  实际误识率 FAR: 0.0011  （不同狗被误判成同一只狗的概率）
  实际正确识别率 TAR: 0.8735  （同一只狗被正确认出的概率）
```

**这一步产出的"推荐相似度阈值"，就是后面 `inference.py` 和后端服务里
要用到的判断标准。** AUC 低于 0.8、或者 TAR 明显偏低（比如低于 70%），
通常说明数据量不够或数据质量有问题，优先去补数据而不是调模型参数。

---

## 5. 用模型做一次真实比对

```bash
python inference.py --checkpoint checkpoints/best.pth \
    --image1 data/val/dog_0001/photo4.jpg \
    --image2 data/val/dog_0001/photo5.jpg \
    --threshold 0.6231
```

（`--threshold` 填上一步 `evaluate.py` 给你的"推荐相似度阈值"）

---

## 6. 导出给后端用

```bash
python export_onnx.py --checkpoint checkpoints/best.pth --output nose_print_model.onnx
```

导出的 `nose_print_model.onnx` 就是可以交给后端"算法服务层"的文件，
Go 服务或者一个独立的推理微服务可以用 ONNX Runtime 加载它，
对外提供"输入图片 -> 输出特征向量"的接口，具体怎么接入见开发方案文档里
的系统架构章节。

---

## 常见问题

**Q: 每只狗只有 1 张照片，能训练吗？**
A: 能跑但效果会打折扣。ArcFace 这种训练方式希望"训练集里的狗"每只都有
多张照片，这样模型才能学到"同一只狗在不同照片间应该长得像"这件事。
如果实在只有 1 张，可以考虑用数据增强（`dataset.py` 里已经加了随机旋转、
亮度变化）"造"出更多样本，但终究不如真实的多角度照片效果好。

**Q: 训练集里的狗和上线后要识别的狗是同一批吗？**
A: 不需要一样。训练集的作用只是"教模型学会怎么区分不同狗的特征"，
学出来的这套"提取特征"的能力可以泛化到没见过的新狗上，这也是为什么
`evaluate.py` 强调要在 val 里放训练时没见过的狗——这才是对线上真实效果
的合理预估。

**Q: 想追求更高精度，可以怎么改？**
A: 几个最直接的方向，按性价比排序：
1. 增加数据量（尤其是每只狗的照片数量和场景多样性）
2. 把 `--backbone` 换成 `resnet50`（更大模型，效果通常更好，但更慢）
3. 调整 `model.py` 里 ArcFace 的 `m`（margin）参数，适当增大能让特征区分度更强，
   但也可能让训练更难收敛，建议一次只调一个参数、小范围试
