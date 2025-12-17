@echo off
echo ========================================
echo YOLOv8 图形界面启动脚本
echo ========================================

echo.
echo 正在启动YOLOv8图形界面...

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
echo 启动图形界面...
python gui_app.py

echo.
echo 图形界面已关闭
pause