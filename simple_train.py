#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
简化训练脚本
只需将标注好的图片和标签文件放入对应目录，运行此脚本即可自动划分数据集并开始训练
"""

import os
import sys
import argparse

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def main():
    parser = argparse.ArgumentParser(description="简化YOLOv8训练流程")
    
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help="预训练模型名称或路径 (默认: yolov8n.pt)"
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
    
    # 构建训练命令
    cmd = f"python scripts/train.py --auto-split --model {args.model} --epochs {args.epochs} --img-size {args.img_size} --batch-size {args.batch_size} --train-ratio {args.train_ratio} --val-ratio {args.val_ratio} --test-ratio {args.test_ratio}"
    
    print("开始简化训练流程...")
    print(f"执行命令: {cmd}")
    
    # 执行训练命令
    os.system(cmd)

if __name__ == "__main__":
    main()