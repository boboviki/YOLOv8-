#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 训练项目使用示例
"""

import os
import shutil

def prepare_example_dataset():
    """
    准备示例数据集结构
    """
    print("准备示例数据集结构...")
    
    # 创建必要的目录（手动划分方式）
    manual_dirs = [
        "datasets/images/train",
        "datasets/images/val",
        "datasets/labels/train",
        "datasets/labels/val"
    ]
    
    # 创建必要的目录（自动划分方式）
    auto_dirs = [
        "datasets/source/images",
        "datasets/source/labels"
    ]
    
    all_dirs = manual_dirs + auto_dirs
    
    for dir_path in all_dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"创建目录: {dir_path}")
    
    print("示例数据集结构准备完成!")
    print("\n使用方式一（手动划分）:")
    print("1. 将您的训练图片放入 datasets/images/train/")
    print("2. 将您的验证图片放入 datasets/images/val/")
    print("3. 将您的训练标签放入 datasets/labels/train/")
    print("4. 将您的验证标签放入 datasets/labels/val/")
    print("5. 修改 datasets/dataset.yaml 中的类别名称")
    print("6. 运行: python scripts/train.py")
    print("\n使用方式二（自动划分）:")
    print("1. 将所有图片放入 datasets/source/images/")
    print("2. 将所有标签放入 datasets/source/labels/")
    print("3. 修改 datasets/dataset.yaml 中的类别名称")
    print("4. 运行: python scripts/train.py --auto-split")
    print("   或运行: python simple_train.py")

def show_dataset_structure():
    """
    显示数据集结构说明
    """
    print("\n数据集结构说明（手动划分方式）:")
    print("""
datasets/
├── images/
│   ├── train/          # 存放训练图片 (JPG, PNG等格式)
│   └── val/            # 存放验证图片 (JPG, PNG等格式)
├── labels/
│   ├── train/          # 存放训练标签 (TXT格式)
│   └── val/            # 存放验证标签 (TXT格式)
└── dataset.yaml        # 数据集配置文件
    """)
    
    print("\n数据集结构说明（自动划分方式）:")
    print("""
datasets/
├── source/             # 源数据目录
│   ├── images/         # 存放所有图片 (JPG, PNG等格式)
│   └── labels/         # 存放所有标签 (TXT格式)
├── images/
│   ├── train/          # 自动生成的训练图片目录
│   ├── val/            # 自动生成的验证图片目录
│   └── test/           # 自动生成的测试图片目录
├── labels/
│   ├── train/          # 自动生成的训练标签目录
│   ├── val/            # 自动生成的验证标签目录
│   └── test/           # 自动生成的测试标签目录
└── dataset.yaml        # 数据集配置文件
    """)
    
    print("\n标签文件格式说明:")
    print("""
每个图像对应一个同名的TXT标签文件，例如：
- 图像文件: datasets/images/train/image1.jpg
- 标签文件: datasets/labels/train/image1.txt

标签文件格式 (YOLO格式):
<class_id> <center_x> <center_y> <width> <height>

参数说明:
- class_id: 类别ID (从0开始)
- center_x: 目标中心点x坐标 (相对于图像宽度的归一化值, 0-1)
- center_y: 目标中心点y坐标 (相对于图像高度的归一化值, 0-1)
- width: 目标宽度 (相对于图像宽度的归一化值, 0-1)
- height: 目标高度 (相对于图像高度的归一化值, 0-1)

示例:
0 0.5 0.5 0.3 0.4    # 类别0, 中心点(0.5,0.5), 宽度0.3, 高度0.4
1 0.2 0.3 0.1 0.2    # 类别1, 中心点(0.2,0.3), 宽度0.1, 高度0.2
    """)

def show_training_examples():
    """
    显示训练命令示例
    """
    print("\n训练命令示例（手动划分方式）:")
    print("""
# 使用默认参数训练
python scripts/train.py

# 使用YOLOv8s模型训练
python scripts/train.py --model yolov8s.pt

# 设置训练轮数和图像尺寸
python scripts/train.py --epochs 50 --img-size 640

# 设置批次大小和使用GPU训练
python scripts/train.py --batch-size 32 --device 0

# 从断点继续训练
python scripts/train.py --resume --model outputs/exp/weights/last.pt
    """)
    
    print("\n训练命令示例（自动划分方式）:")
    print("""
# 使用默认参数训练（自动划分）
python scripts/train.py --auto-split

# 使用YOLOv8s模型训练（自动划分）
python scripts/train.py --auto-split --model yolov8s.pt

# 设置训练轮数和图像尺寸（自动划分）
python scripts/train.py --auto-split --epochs 50 --img-size 640

# 自定义数据集划分比例
python scripts/train.py --auto-split --train-ratio 0.7 --val-ratio 0.2 --test-ratio 0.1

# 使用简化训练脚本
python simple_train.py

# 使用简化训练脚本并自定义参数
python simple_train.py --model yolov8s.pt --epochs 50
    """)

def show_prediction_examples():
    """
    显示推理命令示例
    """
    print("\n推理命令示例:")
    print("""
# 使用训练好的最佳模型进行推理
python scripts/predict.py --model outputs/exp/weights/best.pt --source path/to/image.jpg

# 设置置信度阈值和IOU阈值
python scripts/predict.py --model outputs/exp/weights/best.pt --source path/to/image.jpg --conf 0.3 --iou 0.5

# 对整个目录进行推理
python scripts/predict.py --model outputs/exp/weights/best.pt --source path/to/image/directory

# 显示结果并保存
python scripts/predict.py --model outputs/exp/weights/best.pt --source path/to/image.jpg --show --save
    """)

if __name__ == "__main__":
    print("=" * 60)
    print("YOLOv8 训练项目使用指南")
    print("=" * 60)
    
    prepare_example_dataset()
    show_dataset_structure()
    show_training_examples()
    show_prediction_examples()
    
    print("\n" + "=" * 60)
    print("详细说明请查看 README.md 文件")
    print("=" * 60)