#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据集自动划分脚本
将所有图像和标签文件自动划分为训练集和验证集
"""

import os
import shutil
import random
import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

def convert_xml_to_yolo_format(xml_file, txt_file, class_mapping=None):
    """
    将单个XML文件转换为YOLO格式的TXT文件
    
    Args:
        xml_file (str): XML文件路径
        txt_file (str): 输出TXT文件路径
        class_mapping (dict): 类别映射字典，默认为None，表示使用第一个找到的类别作为类别0
    """
    try:
        # 解析XML文件
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        # 获取图像尺寸
        size = root.find('size')
        if size is not None:
            width_elem = size.find('width')
            height_elem = size.find('height')
            if width_elem is not None and height_elem is not None and width_elem.text and height_elem.text:
                width = int(width_elem.text)
                height = int(height_elem.text)
            else:
                print(f"警告: XML文件 {xml_file} 中图像尺寸信息不完整")
                return False
        else:
            print(f"警告: XML文件 {xml_file} 中未找到图像尺寸信息")
            return False
        
        # 收集所有对象
        objects = root.findall('object')
        if not objects:
            # 如果没有对象，创建空的TXT文件
            with open(txt_file, 'w') as f:
                pass
            return True
        
        # 如果没有提供类别映射，则自动创建
        auto_class_mapping = {}
        current_id = 0
        
        # 转换每个对象
        yolo_lines = []
        for obj in objects:
            # 获取类别名称
            name_elem = obj.find('name')
            if name_elem is None or name_elem.text is None:
                print(f"警告: 对象中未找到类别名称")
                continue
            class_name = name_elem.text
            
            # 如果没有提供类别映射，则自动分配ID
            if class_mapping is None:
                if class_name not in auto_class_mapping:
                    auto_class_mapping[class_name] = current_id
                    current_id += 1
                class_id = auto_class_mapping[class_name]
            else:
                # 检查类别是否在映射中
                if class_name not in class_mapping:
                    print(f"警告: 类别 '{class_name}' 不在类别映射中，跳过")
                    continue
                class_id = class_mapping[class_name]
            
            # 获取边界框坐标
            bbox = obj.find('bndbox')
            if bbox is None:
                print(f"警告: 对象中未找到边界框")
                continue
                    
            xmin_elem = bbox.find('xmin')
            ymin_elem = bbox.find('ymin')
            xmax_elem = bbox.find('xmax')
            ymax_elem = bbox.find('ymax')
                    
            if xmin_elem is None or ymin_elem is None or xmax_elem is None or ymax_elem is None or \
               xmin_elem.text is None or ymin_elem.text is None or xmax_elem.text is None or ymax_elem.text is None:
                print(f"警告: 边界框坐标信息不完整")
                continue
                    
            xmin = int(xmin_elem.text)
            ymin = int(ymin_elem.text)
            xmax = int(xmax_elem.text)
            ymax = int(ymax_elem.text)
            
            # 转换为YOLO格式 (center_x, center_y, width, height)
            # 所有值都需要归一化到0-1之间
            center_x = ((xmin + xmax) / 2) / width
            center_y = ((ymin + ymax) / 2) / height
            bbox_width = (xmax - xmin) / width
            bbox_height = (ymax - ymin) / height
            
            # 添加到结果列表
            yolo_lines.append(f"{class_id} {center_x:.6f} {center_y:.6f} {bbox_width:.6f} {bbox_height:.6f}")
        
        # 写入TXT文件
        with open(txt_file, 'w') as f:
            f.write('\n'.join(yolo_lines))
        
        return True
        
    except Exception as e:
        print(f"转换文件 {xml_file} 时出错: {str(e)}")
        return False

def split_dataset(
    source_images_dir,
    source_labels_dir,
    target_dir,
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1,
    seed=42,
    class_mapping=None
):
    """
    自动划分数据集
    
    Args:
        source_images_dir (str): 源图像目录
        source_labels_dir (str): 源标签目录
        target_dir (str): 目标目录
        train_ratio (float): 训练集比例
        val_ratio (float): 验证集比例
        test_ratio (float): 测试集比例
        seed (int): 随机种子
        class_mapping (dict): 类别映射字典
    """
    
    # 设置随机种子
    random.seed(seed)
    
    # 创建目标目录结构
    train_images_dir = os.path.join(target_dir, "images", "train")
    val_images_dir = os.path.join(target_dir, "images", "val")
    test_images_dir = os.path.join(target_dir, "images", "test")
    
    train_labels_dir = os.path.join(target_dir, "labels", "train")
    val_labels_dir = os.path.join(target_dir, "labels", "val")
    test_labels_dir = os.path.join(target_dir, "labels", "test")
    
    for directory in [train_images_dir, val_images_dir, test_images_dir,
                      train_labels_dir, val_labels_dir, test_labels_dir]:
        os.makedirs(directory, exist_ok=True)
    
    # 获取所有图像文件
    image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]
    image_files = []
    
    for ext in image_extensions:
        image_files.extend(Path(source_images_dir).glob(f"*{ext}"))
        image_files.extend(Path(source_images_dir).glob(f"*{ext.upper()}"))
    
    # 按文件名排序以确保一致性
    image_files = sorted([f.name for f in image_files])
    
    if not image_files:
        print(f"警告: 在 {source_images_dir} 中未找到图像文件")
        return
    
    print(f"找到 {len(image_files)} 个图像文件")
    
    # 打乱文件列表
    random.shuffle(image_files)
    
    # 计算划分点
    total_files = len(image_files)
    train_count = int(total_files * train_ratio)
    val_count = int(total_files * val_ratio)
    
    # 确保至少有一个验证样本
    if val_count == 0 and total_files > 1:
        val_count = 1
    
    # 划分数据集
    train_files = image_files[:train_count]
    val_files = image_files[train_count:train_count + val_count]
    test_files = image_files[train_count + val_count:]
    
    print(f"训练集: {len(train_files)} 个文件")
    print(f"验证集: {len(val_files)} 个文件")
    print(f"测试集: {len(test_files)} 个文件")
    
    # 复制文件到对应目录
    def copy_files(file_list, src_img_dir, src_lbl_dir, dst_img_dir, dst_lbl_dir, split_name):
        for filename in file_list:
            # 获取文件名（不包含扩展名）
            stem = Path(filename).stem
            
            # 复制图像文件
            src_img_path = os.path.join(src_img_dir, filename)
            dst_img_path = os.path.join(dst_img_dir, filename)
            
            if os.path.exists(src_img_path):
                shutil.copy2(src_img_path, dst_img_path)
            else:
                print(f"警告: 图像文件 {src_img_path} 不存在")
                continue
            
            # 查找并复制标签文件（优先查找XML，然后查找TXT）
            txt_label_filename = stem + ".txt"
            xml_label_filename = stem + ".xml"
            
            src_txt_lbl_path = os.path.join(src_lbl_dir, txt_label_filename)
            src_xml_lbl_path = os.path.join(src_lbl_dir, xml_label_filename)
            dst_lbl_path = os.path.join(dst_lbl_dir, txt_label_filename)
            
            # 如果存在XML文件，先转换为TXT格式
            if os.path.exists(src_xml_lbl_path):
                if convert_xml_to_yolo_format(src_xml_lbl_path, dst_lbl_path, class_mapping):
                    print(f"已将 {xml_label_filename} 转换为YOLO格式")
                else:
                    print(f"警告: 转换 {xml_label_filename} 失败")
            elif os.path.exists(src_txt_lbl_path):
                # 如果存在TXT文件，直接复制
                shutil.copy2(src_txt_lbl_path, dst_lbl_path)
            else:
                print(f"警告: 标签文件 {src_txt_lbl_path} 和 {src_xml_lbl_path} 均不存在，创建空标签文件")
                # 创建空标签文件
                with open(dst_lbl_path, 'w') as f:
                    pass
    
    # 复制训练集
    copy_files(train_files, source_images_dir, source_labels_dir, 
               train_images_dir, train_labels_dir, "训练")
    
    # 复制验证集
    copy_files(val_files, source_images_dir, source_labels_dir, 
               val_images_dir, val_labels_dir, "验证")
    
    # 复制测试集
    copy_files(test_files, source_images_dir, source_labels_dir, 
               test_images_dir, test_labels_dir, "测试")
    
    print("数据集划分完成!")

def main():
    parser = argparse.ArgumentParser(description="自动划分YOLOv8数据集")
    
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
        "--target",
        type=str,
        default="datasets",
        help="目标目录 (默认: datasets)"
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
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子 (默认: 42)"
    )
    
    # 类别映射参数示例: --class-mapping water=0 other=1
    parser.add_argument(
        "--class-mapping",
        type=str,
        help="类别映射 (格式: class1=id1,class2=id2,... 例如: water=0,other=1)"
    )
    
    args = parser.parse_args()
    
    # 验证比例总和为1
    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        print(f"警告: 数据集比例总和为 {total_ratio}，建议调整为1.0")
    
    # 解析类别映射
    class_mapping = None
    if args.class_mapping:
        class_mapping = {}
        try:
            for item in args.class_mapping.split(','):
                if '=' in item:
                    class_name, class_id = item.split('=')
                    class_mapping[class_name.strip()] = int(class_id.strip())
            print(f"使用类别映射: {class_mapping}")
        except Exception as e:
            print(f"解析类别映射时出错: {str(e)}")
            return
    
    # 执行数据集划分
    split_dataset(
        source_images_dir=args.source_images,
        source_labels_dir=args.source_labels,
        target_dir=args.target,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        class_mapping=class_mapping
    )

if __name__ == "__main__":
    main()