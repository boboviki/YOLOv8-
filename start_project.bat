@echo off
echo ========================================
echo YOLOv8 训练项目启动脚本
echo ========================================

echo.
echo 正在检查项目环境...

REM 检查Python环境
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo 错误: 未找到Python环境，请先安装Python 3.7或更高版本
    pause
    exit /b 1
)

REM 检查依赖包
echo 检查依赖包安装情况...
pip show ultralytics >nul 2>&1
if %errorlevel% neq 0 (
    echo 正在安装依赖包...
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo 错误: 依赖包安装失败
        pause
        exit /b 1
    )
    echo 依赖包安装完成
) else (
    echo 依赖包已安装
)

echo.
echo 项目环境检查完成！

echo.
echo 下一步操作指南：
echo 1. 准备您的数据集：
echo    - 将训练图像放入 datasets/images/train/
echo    - 将验证图像放入 datasets/images/val/
echo    - 将训练标签放入 datasets/labels/train/
echo    - 将验证标签放入 datasets/labels/val/
echo 2. 修改 datasets/dataset.yaml 中的类别名称
echo 3. 运行训练命令: python scripts/train.py

echo.
echo 查看详细说明请打开 README.md 文件
echo 运行示例: python example_usage.py

echo.
echo 项目已准备就绪！
pause