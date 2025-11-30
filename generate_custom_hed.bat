@echo off
REM 自定义 HED 生成工具

echo ========================================
echo 自定义 HED 生成工具
echo ========================================
echo.

if "%1"=="" (
    echo 使用方法:
    echo   generate_custom_hed.bat ^<图像路径^> [输出目录]
    echo.
    echo 示例:
    echo   generate_custom_hed.bat test_imgs\dog.png
    echo   generate_custom_hed.bat my_image.jpg my_edges
    echo.
    echo 功能:
    echo   - 生成多种边缘检测结果（Canny、Sobel、HED等）
    echo   - 自动保存到指定目录
    echo   - 可在 gradio_object_removal.py 中上传使用
    echo.
    pause
    exit /b 1
)

python generate_custom_hed.py %*

echo.
pause



