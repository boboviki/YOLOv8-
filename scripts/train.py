#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 训练脚本
"""

import argparse
import os
import sys
import shutil
from ultralytics import YOLO
import warnings

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.prepare_dataset import split_dataset

# 忽略警告信息
warnings.filterwarnings("ignore")

def train_model(
    model_name="yolov8n.pt",
    data_config="datasets/dataset.yaml",
    epochs=100,
    img_size=640,
    batch_size=16,
    project="outputs",
    name="exp",
    device=None,
    resume=False,
    auto_split=False,
    source_images_dir="datasets/source/images",
    source_labels_dir="datasets/source/labels",
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1
):
    """
    训练YOLOv8模型
    
    Args:
        model_name (str): 预训练模型名称或路径
        data_config (str): 数据集配置文件路径
        epochs (int): 训练轮数
        img_size (int): 输入图像大小
        batch_size (int): 批次大小
        project (str): 项目输出目录
        name (str): 实验名称
        device (str): 训练设备 (None=自动, 0=GPU 0, cpu=CPU)
        resume (bool): 是否从断点继续训练
        auto_split (bool): 是否自动划分数据集
        source_images_dir (str): 源图像目录
        source_labels_dir (str): 源标签目录
        train_ratio (float): 训练集比例
        val_ratio (float): 验证集比例
        test_ratio (float): 测试集比例
    """
    
    print(f"开始训练YOLOv8模型...")
    print(f"模型: {model_name}")
    print(f"数据集配置: {data_config}")
    print(f"训练轮数: {epochs}")
    print(f"图像尺寸: {img_size}")
    print(f"批次大小: {batch_size}")
    print(f"输出目录: {project}/{name}")
    print(f"自动划分数据集: {auto_split}")
    print("-" * 50)
    
    try:
        # 如果需要自动划分数据集
        if auto_split:
            print("自动划分数据集...")
            split_dataset(
                source_images_dir=source_images_dir,
                source_labels_dir=source_labels_dir,
                target_dir="datasets",
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio
            )
            print("数据集划分完成!")
        
        # 加载预训练模型
        if resume:
            # 从断点继续训练
            model = YOLO(model_name)
            print(f"从 {model_name} 断点继续训练")
        else:
            # 从预训练模型开始训练
            model = YOLO(model_name)
            print(f"加载预训练模型: {model_name}")
        
        # 开始训练
        results = model.train(
            data=data_config,
            epochs=epochs,
            imgsz=img_size,
            batch=batch_size,
            project=project,
            name=name,
            device=device,
            resume=resume
        )
        
        print("\n训练完成!")
        print(f"模型保存在: {project}/{name}/weights/")
        return results
        
    except Exception as e:
        print(f"训练过程中发生错误: {str(e)}")
        raise e

def main():
    parser = argparse.ArgumentParser(description="训练YOLOv8目标检测模型")
    
    parser.add_argument(
        "--model", 
        type=str, 
        default="yolov8n.pt", 
        help="预训练模型名称或路径 (默认: yolov8n.pt)"
    )
    
    parser.add_argument(
        "--data", 
        type=str, 
        default="datasets/dataset.yaml", 
        help="数据集配置文件路径 (默认: datasets/dataset.yaml)"
    )
    
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=100, 
        help="训练轮数 (默认: 100)"
    )
    
    parser.add_argument(
        "--img-size", 
        type=int, 
        default=640, 
        help="输入图像大小 (默认: 640)"
    )
    
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=16, 
        help="批次大小 (默认: 16)"
    )
    
    parser.add_argument(
        "--project", 
        type=str, 
        default="outputs", 
        help="项目输出目录 (默认: outputs)"
    )
    
    parser.add_argument(
        "--name", 
        type=str, 
        default="exp", 
        help="实验名称 (默认: exp)"
    )
    
    parser.add_argument(
        "--device", 
        type=str, 
        default=None, 
        help="训练设备 (默认: 自动选择)"
    )
    
    parser.add_argument(
        "--resume", 
        action="store_true", 
        help="从断点继续训练"
    )
    
    parser.add_argument(
        "--auto-split", 
        action="store_true", 
        help="自动划分数据集"
    )
    
    parser.add_argument(
        "--source-images", 
        type=str, 
        default="datasets/source/images", 
        help="源图像目录 (默认: datasets/source/images)"
    )
    
    parser.add_argument(
        "--source-labels", 
        type=str, 
        default="datasets/source/labels", 
        help="源标签目录 (默认: datasets/source/labels)"
    )
    
    parser.add_argument(
        "--train-ratio", 
        type=float, 
        default=0.8, 
        help="训练集比例 (默认: 0.8)"
    )
    
    parser.add_argument(
        "--val-ratio", 
        type=float, 
        default=0.1, 
        help="验证集比例 (默认: 0.1)"
    )
    
    parser.add_argument(
        "--test-ratio", 
        type=float, 
        default=0.1, 
        help="测试集比例 (默认: 0.1)"
    )
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.project, exist_ok=True)
    
    # 开始训练
    train_model(
        model_name=args.model,
        data_config=args.data,
        epochs=args.epochs,
        img_size=args.img_size,
        batch_size=args.batch_size,
        project=args.project,
        name=args.name,
        device=args.device,
        resume=args.resume,
        auto_split=args.auto_split,
        source_images_dir=args.source_images,
        source_labels_dir=args.source_labels,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio
    )

if __name__ == "__main__":
    main()