# 水果成熟度与缺陷视觉识别系统

## 1. 项目简介

本项目面向水果自动化检测与传送带分拣场景，利用计算机视觉技术识别水果种类、成熟度及腐烂状态，为后续自动分拣控制提供视觉数据。

当前阶段以苹果、橙子为主要识别对象，采用 YOLO11n 目标检测模型进行训练、测试和模型导出，并以 MaixCAM Pro 作为目标部署设备。

## 2. 项目环境

- 操作系统：Windows
- Python 环境：Anaconda
- Conda 环境名称：`geek_yolo`
- 深度学习框架：PyTorch
- 目标检测框架：Ultralytics YOLO11
- GPU：NVIDIA GeForce RTX 4060 Laptop GPU
- 目标部署设备：MaixCAM Pro

## 3. 项目目录结构

```text
Geek_Project/
│
├── datasets/                  # 数据集及标注文件
│
├── deployment/                # 模型部署相关文件
│   └── onnx/                  # ONNX 导出模型
│
├── pretrained/                # 预训练模型及权重
│   ├── yolo11n.pt
│   └── maix_fruit classification/
│       ├── main.py
│       ├── model-113189.kmodel
│       └── report.json
│
├── reports/                   # 模型测试报告
│   └── clean_v2_test_report.md
│
├── runs/                      # YOLO 训练及推理结果
│   ├── apple_orange_yolo11n_clean_v2/
│   ├── detect/
│   └── archived_evaluations/
│
├── scripts/                   # 项目代码
│   ├── dataset/                # 数据集处理
│   ├