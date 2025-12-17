#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 推理脚本
"""

import argparse
import os
import cv2
import torch
from ultralytics import YOLO
import numpy as np
import warnings

# 忽略警告信息
warnings.filterwarnings("ignore")

def predict_image(
    model_path,
    source,
    conf_threshold=0.25,
    iou_threshold=0.45,
    save=True,
    show=False,
    project="outputs",
    name="predict"
):
    """
    使用训练好的YOLOv8模型进行推理
    
    Args:
        model_path (str): 训练好的模型路径
        source (str): 输入源 (图像路径、目录或URL)
        conf_threshold (float): 置信度阈值
        iou_threshold (float): IOU阈值
        save (bool): 是否保存结果
        show (bool): 是否显示结果
        project (str): 输出项目目录
        name (str): 输出目录名称
    """
    
    print(f"开始使用模型 {model_path} 进行推理...")
    print(f"输入源: {source}")
    print(f"置信度阈值: {conf_threshold}")
    print(f"IOU阈值: {iou_threshold}")
    print("-" * 50)
    
    try:
        # 加载训练好的模型
        model = YOLO(model_path)
        print(f"成功加载模型: {model_path}")
        
        # 进行推理
        results = model.predict(
            source=source,
            conf=conf_threshold,
            iou=iou_threshold,
            save=save,
            show=show,
            project=project,
            name=name
        )
        
        print(f"\n推理完成!")
        print(f"结果保存在: {project}/{name}/")
        
        # 显示部分结果信息
        for i, result in enumerate(results):
            print(f"图像 {i+1}:")
            print(f"  检测到 {len(result.boxes)} 个目标")
            if len(result.boxes) > 0:
                classes = result.boxes.cls.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                for j, (cls, conf) in enumerate(zip(classes, confidences)):
                    print(f"    目标 {j+1}: 类别 {int(cls)}, 置信度 {conf:.2f}")
        
        return results
        
    except Exception as e:
        print(f"推理过程中发生错误: {str(e)}")
        raise e

def main():
    parser = argparse.ArgumentParser(description="使用YOLOv8模型进行推理")
    
    parser.add_argument(
        "--model", 
        type=str, 
        required=True,
        help="训练好的模型路径 (例如: outputs/exp/weights/best.pt)"
    )
    
    parser.add_argument(
        "--source", 
        type=str, 
        required=True,
        help="输入源 (图像路径、目录)"
    )
    
    parser.add_argument(
        "--conf", 
        type=float, 
        default=0.25,
        help="置信度阈值 (默认: 0.25)"
    )
    
    parser.add_argument(
        "--iou", 
        type=float, 
        default=0.45,
        help="IOU阈值 (默认: 0.45)"
    )
    
    parser.add_argument(
        "--save", 
        action="store_true",
        default=True,
        help="保存结果图像 (默认: True)"
    )
    
    parser.add_argument(
        "--show", 
        action="store_true",
        help="显示结果图像"
    )
    
    parser.add_argument(
        "--project", 
        type=str, 
        default="outputs",
        help="输出项目目录 (默认: outputs)"
    )
    
    parser.add_argument(
        "--name", 
        type=str, 
        default="predict",
        help="输出目录名称 (默认: predict)"
    )
    
    args = parser.parse_args()
    
    # 检查模型文件是否存在
    if not os.path.exists(args.model):
        print(f"错误: 模型文件 {args.model} 不存在")
        return
    
    # 检查输入源是否存在
    if not os.path.exists(args.source):
        print(f"错误: 输入源 {args.source} 不存在")
        return
    
    # 创建输出目录
    os.makedirs(args.project, exist_ok=True)
    
    # 开始推理
    predict_image(
        model_path=args.model,
        source=args.source,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        save=args.save,
        show=args.show,
        project=args.project,
        name=args.name
    )

if __name__ == "__main__":
    main()