#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将XML格式标签转换为YOLO格式标签
"""

import os
import xml.etree.ElementTree as ET
from pathlib import Path
import argparse

def convert_xml_to_yolo(xml_file, txt_file, class_mapping):
    """
    将单个XML文件转换为YOLO格式的TXT文件
    
    Args:
        xml_file (str): XML文件路径
        txt_file (str): 输出TXT文件路径
        class_mapping (dict): 类别映射字典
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
        
        # 转换每个对象
        yolo_lines = []
        for obj in objects:
            # 获取类别名称
            name_elem = obj.find('name')
            if name_elem is None or name_elem.text is None:
                print(f"警告: 对象中未找到类别名称")
                continue
            class_name = name_elem.text
            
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

def convert_dataset(source_labels_dir, target_labels_dir, class_mapping):
    """
    转换整个数据集的标签格式
    
    Args:
        source_labels_dir (str): 源标签目录（XML格式）
        target_labels_dir (str): 目标标签目录（TXT格式）
        class_mapping (dict): 类别映射字典
    """
    # 创建目标目录
    os.makedirs(target_labels_dir, exist_ok=True)
    
    # 获取所有XML文件
    xml_files = list(Path(source_labels_dir).glob("*.xml"))
    
    if not xml_files:
        print(f"警告: 在 {source_labels_dir} 中未找到XML文件")
        return
    
    print(f"找到 {len(xml_files)} 个XML文件")
    
    # 转换每个文件
    success_count = 0
    for xml_file in xml_files:
        # 构建目标TXT文件路径
        txt_file = os.path.join(target_labels_dir, xml_file.stem + ".txt")
        
        # 转换文件
        if convert_xml_to_yolo(str(xml_file), txt_file, class_mapping):
            success_count += 1
        else:
            print(f"转换失败: {xml_file}")
    
    print(f"成功转换 {success_count}/{len(xml_files)} 个文件")

def main():
    parser = argparse.ArgumentParser(description="将XML格式标签转换为YOLO格式标签")
    
    parser.add_argument(
        "--source-labels",
        type=str,
        default="datasets/source/labels",
        help="源标签目录 (XML格式) (默认: datasets/source/labels)"
    )
    
    parser.add_argument(
        "--target-labels",
        type=str,
        default="datasets/source/yolo_labels",
        help="目标标签目录 (TXT格式) (默认: datasets/source/yolo_labels)"
    )
    
    # 类别映射参数示例: --class-mapping water=0 other=1
    parser.add_argument(
        "--class-mapping",
        type=str,
        required=True,
        help="类别映射 (格式: class1=id1,class2=id2,... 例如: water=0,other=1)"
    )
    
    args = parser.parse_args()
    
    # 解析类别映射
    class_mapping = {}
    try:
        for item in args.class_mapping.split(','):
            if '=' in item:
                class_name, class_id = item.split('=')
                class_mapping[class_name.strip()] = int(class_id.strip())
    except Exception as e:
        print(f"解析类别映射时出错: {str(e)}")
        return
    
    print(f"类别映射: {class_mapping}")
    
    # 执行转换
    convert_dataset(args.source_labels, args.target_labels, class_mapping)

if __name__ == "__main__":
    main()