#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 训练和推理图形界面
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from PIL import Image, ImageTk
import os
import sys
import threading
import subprocess
import shutil
from pathlib import Path
import re

class YOLOv8GUI:
    def __init__(self, root):
        self.root = root
        self.root.title("YOLOv8 训练和推理工具")
        self.root.geometry("1000x700")
        self.root.minsize(800, 600)
        
        # 设置项目根目录
        self.project_dir = os.path.dirname(os.path.abspath(__file__))
        
        # 训练相关变量
        self.training_process = None
        self.is_training = False
        
        # 推理相关变量
        self.inference_process = None
        self.is_inference = False
        self.current_image = None  # 当前显示的图像
        
        # 创建界面
        self.create_widgets()
        
    def create_widgets(self):
        # 创建主框架
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky="nesw")
        
        # 配置网格权重
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # 标题
        title_label = ttk.Label(main_frame, text="YOLOv8 训练和推理工具", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # 数据集选择区域
        dataset_frame = ttk.LabelFrame(main_frame, text="数据集设置", padding="10")
        dataset_frame.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(0, 10))
        dataset_frame.columnconfigure(1, weight=1)
        
        # 数据集路径选择
        ttk.Label(dataset_frame, text="数据集路径:").grid(row=0, column=0, sticky="w")
        self.dataset_path_var = tk.StringVar(value=os.path.join(self.project_dir, "datasets", "source"))
        self.dataset_path_entry = ttk.Entry(dataset_frame, textvariable=self.dataset_path_var, width=50)
        self.dataset_path_entry.grid(row=0, column=1, sticky="ew", padx=(5, 5))
        ttk.Button(dataset_frame, text="浏览", command=self.browse_dataset).grid(row=0, column=2)
        
        # 训练参数设置
        train_params_frame = ttk.LabelFrame(main_frame, text="训练参数", padding="10")
        train_params_frame.grid(row=2, column=0, sticky="ewn", pady=(0, 10))
        train_params_frame.columnconfigure(1, weight=1)
        
        # 模型选择
        ttk.Label(train_params_frame, text="模型:").grid(row=0, column=0, sticky="w")
        self.model_var = tk.StringVar(value="yolov8n.pt")
        model_combo = ttk.Combobox(train_params_frame, textvariable=self.model_var, 
                                  values=["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"])
        model_combo.grid(row=0, column=1, sticky="ew", padx=(5, 0))
        
        # 训练轮数
        ttk.Label(train_params_frame, text="训练轮数:").grid(row=1, column=0, sticky="w", pady=(5, 0))
        self.epochs_var = tk.StringVar(value="100")
        ttk.Entry(train_params_frame, textvariable=self.epochs_var, width=10).grid(row=1, column=1, sticky="w", padx=(5, 0), pady=(5, 0))
        
        # 图像尺寸
        ttk.Label(train_params_frame, text="图像尺寸:").grid(row=2, column=0, sticky="w", pady=(5, 0))
        self.img_size_var = tk.StringVar(value="640")
        ttk.Entry(train_params_frame, textvariable=self.img_size_var, width=10).grid(row=2, column=1, sticky="w", padx=(5, 0), pady=(5, 0))
        
        # 批次大小
        ttk.Label(train_params_frame, text="批次大小:").grid(row=3, column=0, sticky="w", pady=(5, 0))
        self.batch_size_var = tk.StringVar(value="16")
        ttk.Entry(train_params_frame, textvariable=self.batch_size_var, width=10).grid(row=3, column=1, sticky="w", padx=(5, 0), pady=(5, 0))
        
        # 训练集比例
        ttk.Label(train_params_frame, text="训练集比例:").grid(row=4, column=0, sticky="w", pady=(5, 0))
        self.train_ratio_var = tk.StringVar(value="0.8")
        ttk.Entry(train_params_frame, textvariable=self.train_ratio_var, width=10).grid(row=4, column=1, sticky="w", padx=(5, 0), pady=(5, 0))
        
        # 验证集比例
        ttk.Label(train_params_frame, text="验证集比例:").grid(row=5, column=0, sticky="w", pady=(5, 0))
        self.val_ratio_var = tk.StringVar(value="0.1")
        ttk.Entry(train_params_frame, textvariable=self.val_ratio_var, width=10).grid(row=5, column=1, sticky="w", padx=(5, 0), pady=(5, 0))
        
        # 测试集比例
        ttk.Label(train_params_frame, text="测试集比例:").grid(row=6, column=0, sticky="w", pady=(5, 0))
        self.test_ratio_var = tk.StringVar(value="0.1")
        ttk.Entry(train_params_frame, textvariable=self.test_ratio_var, width=10).grid(row=6, column=1, sticky="w", padx=(5, 0), pady=(5, 0))
        
        # 训练设备选择
        ttk.Label(train_params_frame, text="训练设备:").grid(row=7, column=0, sticky="w", pady=(5, 0))
        self.device_var = tk.StringVar(value="GPU (自动)")
        device_combo = ttk.Combobox(train_params_frame, textvariable=self.device_var, 
                                  values=["GPU (自动)", "CPU"])
        device_combo.grid(row=7, column=1, sticky="ew", padx=(5, 0), pady=(5, 0))
        
        # 训练控制按钮
        train_button_frame = ttk.Frame(train_params_frame)
        train_button_frame.grid(row=8, column=0, columnspan=2, pady=(10, 0))
        
        self.train_button = ttk.Button(train_button_frame, text="开始训练", command=self.start_training)
        self.train_button.pack(side=tk.LEFT, padx=(0, 5))
        
        self.stop_train_button = ttk.Button(train_button_frame, text="停止训练", command=self.stop_training, state=tk.DISABLED)
        self.stop_train_button.pack(side=tk.LEFT, padx=(5, 0))
        
        # 推理区域
        inference_frame = ttk.LabelFrame(main_frame, text="模型推理", padding="10")
        inference_frame.grid(row=2, column=1, sticky="nesw", pady=(0, 10), padx=(10, 0))
        inference_frame.columnconfigure(1, weight=1)
        inference_frame.rowconfigure(3, weight=1)
        
        # 模型路径选择
        ttk.Label(inference_frame, text="模型路径:").grid(row=0, column=0, sticky="w")
        self.model_path_var = tk.StringVar(value=os.path.join(self.project_dir, "outputs", "exp", "weights", "best.pt"))
        self.model_path_entry = ttk.Entry(inference_frame, textvariable=self.model_path_var, width=30)
        self.model_path_entry.grid(row=0, column=1, sticky="ew", padx=(5, 5))
        ttk.Button(inference_frame, text="浏览", command=self.browse_model).grid(row=0, column=2)
        
        # 图像路径选择
        ttk.Label(inference_frame, text="图像路径:").grid(row=1, column=0, sticky="w", pady=(5, 0))
        self.image_path_var = tk.StringVar()
        self.image_path_entry = ttk.Entry(inference_frame, textvariable=self.image_path_var, width=30)
        self.image_path_entry.grid(row=1, column=1, sticky="ew", padx=(5, 5), pady=(5, 0))
        ttk.Button(inference_frame, text="浏览", command=self.browse_image).grid(row=1, column=2, pady=(5, 0))
        
        # 推理控制按钮
        infer_button_frame = ttk.Frame(inference_frame)
        infer_button_frame.grid(row=2, column=0, columnspan=3, pady=(10, 10))
        
        self.infer_button = ttk.Button(infer_button_frame, text="开始推理", command=self.start_inference)
        self.infer_button.pack(side=tk.LEFT, padx=(0, 5))
        
        self.stop_infer_button = ttk.Button(infer_button_frame, text="停止推理", command=self.stop_inference, state=tk.DISABLED)
        self.stop_infer_button.pack(side=tk.LEFT, padx=(5, 0))
        
        # 推理结果显示
        ttk.Label(inference_frame, text="推理结果:").grid(row=3, column=0, sticky="wn", pady=(10, 0))
        self.result_frame = ttk.Frame(inference_frame)
        self.result_frame.grid(row=3, column=1, columnspan=2, sticky="nesw", pady=(10, 0))
        self.result_frame.columnconfigure(0, weight=1)
        self.result_frame.rowconfigure(0, weight=1)
        
        # 结果显示区域
        self.result_canvas = tk.Canvas(self.result_frame, bg="white")
        self.result_canvas.grid(row=0, column=0, sticky="nesw")
        
        # 滚动条
        result_scrollbar_y = ttk.Scrollbar(self.result_frame, orient=tk.VERTICAL, command=self.result_canvas.yview)
        result_scrollbar_y.grid(row=0, column=1, sticky="ns")
        result_scrollbar_x = ttk.Scrollbar(self.result_frame, orient=tk.HORIZONTAL, command=self.result_canvas.xview)
        result_scrollbar_x.grid(row=1, column=0, sticky="ew")
        
        self.result_canvas.configure(yscrollcommand=result_scrollbar_y.set, xscrollcommand=result_scrollbar_x.set)
        
        # 日志显示区域
        log_frame = ttk.LabelFrame(main_frame, text="运行日志", padding="10")
        log_frame.grid(row=3, column=0, columnspan=2, sticky="nesw", pady=(0, 10))
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        
        self.log_text = scrolledtext.ScrolledText(log_frame, height=10)
        self.log_text.grid(row=0, column=0, sticky="nesw")
        
        # 清除日志按钮
        clear_log_button = ttk.Button(log_frame, text="清除日志", command=self.clear_log)
        clear_log_button.grid(row=1, column=0, pady=(5, 0))
        
        # 初始化日志
        self.log("YOLOv8 图形界面已启动")
        self.log(f"项目目录: {self.project_dir}")
        
    def browse_dataset(self):
        """浏览数据集路径"""
        folder_path = filedialog.askdirectory(initialdir=self.dataset_path_var.get())
        if folder_path:
            self.dataset_path_var.set(folder_path)
            
    def browse_model(self):
        """浏览模型路径"""
        file_path = filedialog.askopenfilename(
            initialdir=os.path.dirname(self.model_path_var.get()),
            filetypes=[("PyTorch模型文件", "*.pt"), ("所有文件", "*.*")]
        )
        if file_path:
            self.model_path_var.set(file_path)
            
    def browse_image(self):
        """浏览图像路径"""
        file_path = filedialog.askopenfilename(
            initialdir=self.image_path_var.get(),
            filetypes=[("图像文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")]
        )
        if file_path:
            self.image_path_var.set(file_path)
            # 选择图片后立即显示
            self.display_original_image(file_path)
            
    def display_original_image(self, image_path):
        """显示原始图像"""
        try:
            # 清除之前的显示
            for widget in self.result_canvas.winfo_children():
                widget.destroy()
                
            if os.path.exists(image_path):
                # 加载并显示图像
                image = Image.open(image_path)
                
                # 调整图像大小以适应显示区域
                canvas_width = max(self.result_canvas.winfo_width(), 400)
                canvas_height = max(self.result_canvas.winfo_height(), 300)
                
                if canvas_width > 1 and canvas_height > 1:
                    # 计算缩放比例
                    scale_x = canvas_width / image.width
                    scale_y = canvas_height / image.height
                    scale = min(scale_x, scale_y, 1.0)  # 不放大图像
                    
                    if scale < 1.0:
                        new_width = int(image.width * scale)
                        new_height = int(image.height * scale)
                        # 使用 Image.Resampling.LANCZOS 替代已弃用的 Image.LANCZOS
                        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
                
                # 转换为PhotoImage
                photo = ImageTk.PhotoImage(image)
                
                # 在Canvas中显示图像
                self.result_canvas.create_image(0, 0, anchor=tk.NW, image=photo)
                # 通过将引用保存在实例变量中来保持引用
                self.current_image = photo
                
                # 更新滚动区域
                self.result_canvas.configure(scrollregion=self.result_canvas.bbox(tk.ALL))
                
                self.log(f"显示原始图像: {image_path}")
            else:
                self.log("图像文件不存在")
                
        except Exception as e:
            self.log(f"显示原始图像时发生错误: {str(e)}")
            
    def log(self, message):
        """添加日志信息"""
        self.log_text.insert(tk.END, f"{message}\n")
        self.log_text.see(tk.END)
        self.log_text.update()
        
    def clear_log(self):
        """清除日志"""
        self.log_text.delete(1.0, tk.END)
        
    def start_training(self):
        """开始训练"""
        if self.is_training:
            messagebox.showwarning("警告", "训练已在进行中!")
            return
            
        # 检查数据集路径
        dataset_path = self.dataset_path_var.get()
        if not os.path.exists(dataset_path):
            messagebox.showerror("错误", "数据集路径不存在!")
            return
            
        # 检查源图像和标签目录（用于自动划分）
        source_images_dir = os.path.join(dataset_path, "images")
        source_labels_dir = os.path.join(dataset_path, "labels")
        
        # 如果是源数据目录结构，使用images和labels作为源目录
        if os.path.exists(source_images_dir) and os.path.exists(source_labels_dir):
            pass  # 已正确设置
        # 否则假设数据集路径本身就是源目录
        else:
            source_images_dir = dataset_path
            source_labels_dir = dataset_path
            
        if not os.path.exists(source_images_dir):
            messagebox.showerror("错误", f"未找到图像目录: {source_images_dir}")
            return
            
        # 更新界面状态
        self.train_button.config(state=tk.DISABLED)
        self.stop_train_button.config(state=tk.NORMAL)
        self.is_training = True
        
        # 在新线程中运行训练
        training_thread = threading.Thread(target=lambda: self.run_training(source_images_dir, source_labels_dir))
        training_thread.daemon = True
        training_thread.start()
        
    def run_training(self, source_images_dir, source_labels_dir):
        """运行训练过程"""
        try:
            # 获取参数
            model = self.model_var.get()
            epochs = self.epochs_var.get()
            img_size = self.img_size_var.get()
            batch_size = self.batch_size_var.get()
            train_ratio = self.train_ratio_var.get()
            val_ratio = self.val_ratio_var.get()
            test_ratio = self.test_ratio_var.get()
            
            # 构建命令
            cmd = [
                sys.executable, "-u",  # 使用无缓冲输出
                os.path.join(self.project_dir, "scripts", "train.py"),
                "--auto-split",
                "--model", model,
                "--epochs", epochs,
                "--img-size", img_size,
                "--batch-size", batch_size,
                "--train-ratio", train_ratio,
                "--val-ratio", val_ratio,
                "--test-ratio", test_ratio,
                "--source-images", source_images_dir,
                "--source-labels", source_labels_dir
            ]
            
            # 添加设备参数
            device = self.device_var.get()
            if device == "CPU":
                cmd.extend(["--device", "cpu"])
            elif device != "GPU (自动)":  # 如果选择了特定GPU
                cmd.extend(["--device", device])
            
            self.log(f"开始训练: {' '.join(cmd)}")
            
            # 执行命令
            self.training_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                encoding='utf-8',
                errors='ignore',
                bufsize=1
            )
            
            # 实时读取输出
            if self.training_process.stdout is not None:
                for line in self.training_process.stdout:
                    self.log(line.rstrip())
                
            # 等待进程结束
            self.training_process.wait()
            
            if self.training_process.returncode == 0:
                self.log("训练完成!")
                # 更新默认模型路径
                best_model_path = os.path.join(self.project_dir, "outputs", "exp", "weights", "best.pt")
                if os.path.exists(best_model_path):
                    self.model_path_var.set(best_model_path)
            else:
                self.log(f"训练失败，返回码: {self.training_process.returncode}")
                
        except Exception as e:
            self.log(f"训练过程中发生错误: {str(e)}")
        finally:
            self.is_training = False
            self.train_button.config(state=tk.NORMAL)
            self.stop_train_button.config(state=tk.DISABLED)
            self.training_process = None
            
    def stop_training(self):
        """停止训练"""
        if self.training_process and self.is_training:
            self.training_process.terminate()
            self.log("训练已停止")
            
    def start_inference(self):
        """开始推理"""
        if self.is_inference:
            messagebox.showwarning("警告", "推理已在进行中!")
            return
            
        # 检查模型路径
        model_path = self.model_path_var.get()
        if not os.path.exists(model_path):
            messagebox.showerror("错误", "模型文件不存在!")
            return
            
        # 检查图像路径
        image_path = self.image_path_var.get()
        if not os.path.exists(image_path):
            messagebox.showerror("错误", "图像文件不存在!")
            return
            
        # 更新界面状态
        self.infer_button.config(state=tk.DISABLED)
        self.stop_infer_button.config(state=tk.NORMAL)
        self.is_inference = True
        
        # 在新线程中运行推理
        inference_thread = threading.Thread(target=self.run_inference)
        inference_thread.daemon = True
        inference_thread.start()
        
    def run_inference(self):
        """运行推理过程"""
        try:
            # 获取参数
            model_path = self.model_path_var.get()
            image_path = self.image_path_var.get()
            
            # 构建命令
            cmd = [
                sys.executable, "-u",
                os.path.join(self.project_dir, "scripts", "predict.py"),
                "--model", model_path,
                "--source", image_path,
                "--conf", "0.25",
                "--iou", "0.45",
                "--save",
                "--project", os.path.join(self.project_dir, "outputs"),
                "--name", "inference_results"
            ]
            
            self.log(f"开始推理: {' '.join(cmd)}")
            
            # 执行命令
            self.inference_process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                universal_newlines=True,
                encoding='utf-8',
                errors='ignore',
                bufsize=1
            )
            
            # 实时读取输出
            if self.inference_process.stdout is not None:
                for line in self.inference_process.stdout:
                    self.log(line.rstrip())
                
            # 等待进程结束
            self.inference_process.wait()
            
            if self.inference_process.returncode == 0:
                self.log("推理完成!")
                # 显示结果图像
                self.display_inference_result(image_path)
            else:
                self.log(f"推理失败，返回码: {self.inference_process.returncode}")
                
        except Exception as e:
            self.log(f"推理过程中发生错误: {str(e)}")
        finally:
            self.is_inference = False
            self.infer_button.config(state=tk.NORMAL)
            self.stop_infer_button.config(state=tk.DISABLED)
            self.inference_process = None
            
    def find_latest_inference_result_dir(self, project_dir, base_name):
        """
        查找最新的推理结果目录
        当存在 inference_results, inference_results1, inference_results2 时,
        返回最新的那个目录
        """
        base_path = os.path.join(project_dir, base_name)
        
        # 如果基础目录存在且是目录，检查是否有更新的目录
        if os.path.exists(base_path) and os.path.isdir(base_path):
            # 获取项目目录下的所有目录
            parent_dir = os.path.dirname(base_path)
            if os.path.exists(parent_dir):
                dirs = []
                for item in os.listdir(parent_dir):
                    item_path = os.path.join(parent_dir, item)
                    if os.path.isdir(item_path) and item.startswith(base_name):
                        # 提取数字后缀
                        if item == base_name:
                            dirs.append((item_path, 0))  # 无后缀的为0
                        else:
                            # 提取数字部分
                            match = re.search(rf"{re.escape(base_name)}(\d+)", item)
                            if match:
                                dirs.append((item_path, int(match.group(1))))
                
                # 按数字排序，返回最新的目录
                if dirs:
                    dirs.sort(key=lambda x: x[1], reverse=True)
                    return dirs[0][0]
        
        # 如果没找到匹配的目录，返回基础路径
        return base_path
            
    def display_inference_result(self, original_image_path):
        """显示推理结果"""
        try:
            # 清除之前的显示
            for widget in self.result_canvas.winfo_children():
                widget.destroy()
                
            # 构建结果图像路径，查找最新的推理结果目录
            image_name = os.path.basename(original_image_path)
            
            # 查找最新的推理结果目录
            latest_result_dir = self.find_latest_inference_result_dir(
                os.path.join(self.project_dir, "outputs"), "inference_results"
            )
            
            # 在最新目录中查找结果图像
            result_image_path = os.path.join(latest_result_dir, image_name)
            
            # 如果还是找不到，尝试查找任何可能的结果文件
            if not os.path.exists(result_image_path):
                if os.path.exists(latest_result_dir):
                    for file in os.listdir(latest_result_dir):
                        if file.startswith(os.path.splitext(image_name)[0]) and file.endswith(os.path.splitext(image_name)[1]):
                            result_image_path = os.path.join(latest_result_dir, file)
                            break
                
            if os.path.exists(result_image_path):
                # 加载并显示图像
                image = Image.open(result_image_path)
                
                # 调整图像大小以适应显示区域
                canvas_width = max(self.result_canvas.winfo_width(), 400)
                canvas_height = max(self.result_canvas.winfo_height(), 300)
                
                if canvas_width > 1 and canvas_height > 1:
                    # 计算缩放比例
                    scale_x = canvas_width / image.width
                    scale_y = canvas_height / image.height
                    scale = min(scale_x, scale_y, 1.0)  # 不放大图像
                    
                    if scale < 1.0:
                        new_width = int(image.width * scale)
                        new_height = int(image.height * scale)
                        # 使用 Image.Resampling.LANCZOS 替代已弃用的 Image.LANCZOS
                        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)
                
                # 转换为PhotoImage
                photo = ImageTk.PhotoImage(image)
                
                # 在Canvas中显示图像
                self.result_canvas.create_image(0, 0, anchor=tk.NW, image=photo)
                # 通过将引用保存在实例变量中来保持引用
                self.current_image = photo
                
                # 更新滚动区域
                self.result_canvas.configure(scrollregion=self.result_canvas.bbox(tk.ALL))
                
                self.log(f"显示推理结果: {result_image_path}")
                self.log(f"结果来自目录: {latest_result_dir}")
            else:
                self.log("未找到推理结果图像")
                # 列出可能的结果目录内容以帮助调试
                if os.path.exists(latest_result_dir):
                    files = os.listdir(latest_result_dir)
                    self.log(f"最新推理结果目录 ({latest_result_dir}) 中的文件: {files}")
                else:
                    self.log(f"推理结果目录不存在: {latest_result_dir}")
                
        except Exception as e:
            self.log(f"显示推理结果时发生错误: {str(e)}")
            
    def stop_inference(self):
        """停止推理"""
        if self.inference_process and self.is_inference:
            self.inference_process.terminate()
            self.log("推理已停止")

def main():
    root = tk.Tk()
    app = YOLOv8GUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()