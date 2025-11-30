"""
自定义 HED 生成工具
帮助用户从图像生成各种风格的边缘图，用于 gradio_object_removal.py
"""

import cv2
import numpy as np
import sys
import os

def generate_hed_options(image_path, output_dir="custom_hed_outputs"):
    """
    为输入图像生成多种边缘检测结果
    
    Args:
        image_path: 输入图像路径
        output_dir: 输出目录
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 读取图像
    print(f"\n{'='*70}")
    print(f"自定义 HED 生成工具")
    print(f"{'='*70}")
    print(f"\n📖 输入图像: {image_path}")
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ 无法读取图像: {image_path}")
        return
    
    h, w = image.shape[:2]
    print(f"   尺寸: {w}x{h}")
    
    # 转换为灰度图
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 获取基础文件名
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    
    results = {}
    
    print(f"\n🎨 生成各种边缘图...")
    
    # 1. Canny - 标准参数
    print(f"\n  1️⃣  Canny 边缘（标准）")
    canny_std = cv2.Canny(gray, 50, 150)
    output_path = os.path.join(output_dir, f"{base_name}_canny_standard.png")
    cv2.imwrite(output_path, canny_std)
    results["Canny 标准"] = output_path
    print(f"      ✅ {output_path}")
    
    # 2. Canny - 低阈值（更多细节）
    print(f"  2️⃣  Canny 边缘（细节丰富）")
    canny_detail = cv2.Canny(gray, 30, 100)
    output_path = os.path.join(output_dir, f"{base_name}_canny_detail.png")
    cv2.imwrite(output_path, canny_detail)
    results["Canny 细节"] = output_path
    print(f"      ✅ {output_path}")
    
    # 3. Canny - 高阈值（只保留强边缘）
    print(f"  3️⃣  Canny 边缘（仅强边缘）")
    canny_strong = cv2.Canny(gray, 100, 200)
    output_path = os.path.join(output_dir, f"{base_name}_canny_strong.png")
    cv2.imwrite(output_path, canny_strong)
    results["Canny 强边缘"] = output_path
    print(f"      ✅ {output_path}")
    
    # 4. Sobel 边缘
    print(f"  4️⃣  Sobel 边缘")
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = np.sqrt(sobelx**2 + sobely**2)
    sobel = np.uint8(sobel / sobel.max() * 255)
    output_path = os.path.join(output_dir, f"{base_name}_sobel.png")
    cv2.imwrite(output_path, sobel)
    results["Sobel"] = output_path
    print(f"      ✅ {output_path}")
    
    # 5. Laplacian 边缘
    print(f"  5️⃣  Laplacian 边缘")
    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    laplacian = np.uint8(np.abs(laplacian) / np.abs(laplacian).max() * 255)
    output_path = os.path.join(output_dir, f"{base_name}_laplacian.png")
    cv2.imwrite(output_path, laplacian)
    results["Laplacian"] = output_path
    print(f"      ✅ {output_path}")
    
    # 6. 尝试 HED（如果可用）
    try:
        print(f"  6️⃣  HED 边缘（标准）")
        from annotator.hed_opencv import HEDDetector
        detector = HEDDetector()
        hed = detector(image)
        output_path = os.path.join(output_dir, f"{base_name}_hed_standard.png")
        cv2.imwrite(output_path, hed)
        results["HED 标准"] = output_path
        print(f"      ✅ {output_path}")
        
        # 7. HED 增强版
        print(f"  7️⃣  HED 边缘（增强）")
        hed_enhanced = cv2.convertScaleAbs(hed, alpha=1.5, beta=0)
        output_path = os.path.join(output_dir, f"{base_name}_hed_enhanced.png")
        cv2.imwrite(output_path, hed_enhanced)
        results["HED 增强"] = output_path
        print(f"      ✅ {output_path}")
        
        # 8. HED 简化版
        print(f"  8️⃣  HED 边缘（简化）")
        _, hed_simple = cv2.threshold(hed, 127, 255, cv2.THRESH_BINARY)
        output_path = os.path.join(output_dir, f"{base_name}_hed_simple.png")
        cv2.imwrite(output_path, hed_simple)
        results["HED 简化"] = output_path
        print(f"      ✅ {output_path}")
        
    except Exception as e:
        print(f"  ⚠️  HED 不可用: {e}")
        print(f"      提示: 可使用 Legacy HED 或只使用 Canny/Sobel")
    
    # 9. 组合：HED + Canny
    if "HED 标准" in results:
        print(f"  9️⃣  混合边缘（HED + Canny）")
        hed = cv2.imread(results["HED 标准"], cv2.IMREAD_GRAYSCALE)
        fused = cv2.max(hed, canny_std)
        output_path = os.path.join(output_dir, f"{base_name}_fused.png")
        cv2.imwrite(output_path, fused)
        results["混合"] = output_path
        print(f"      ✅ {output_path}")
    
    print(f"\n{'='*70}")
    print(f"✅ 完成！生成了 {len(results)} 个边缘图")
    print(f"{'='*70}")
    
    print(f"\n📊 生成的文件:")
    for name, path in results.items():
        file_size = os.path.getsize(path) / 1024
        print(f"   • {name:15s} → {path} ({file_size:.1f} KB)")
    
    print(f"\n💡 使用方法:")
    print(f"   1. 打开 {output_dir} 文件夹")
    print(f"   2. 预览各个边缘图，选择最满意的")
    print(f"   3. 在 gradio_object_removal.py 中:")
    print(f"      - 勾选「使用自定义 HED 图」")
    print(f"      - 上传选中的边缘图")
    print(f"   4. 开始修复")
    
    print(f"\n🎨 推荐选择:")
    print(f"   • 细节丰富的场景 → Canny 细节 或 HED 标准")
    print(f"   • 简洁风格      → Canny 强边缘 或 HED 简化")
    print(f"   • 最佳质量      → HED 增强 或 混合")
    
    return results


def compare_edges(image_path, output_path="edge_comparison.png"):
    """
    生成边缘对比图
    
    Args:
        image_path: 输入图像路径
        output_path: 输出对比图路径
    """
    print(f"\n生成对比图...")
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ 无法读取图像")
        return
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 生成几种主要边缘
    canny = cv2.Canny(gray, 50, 150)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel = np.uint8(sobel / sobel.max() * 255)
    
    # 尝试 HED
    try:
        from annotator.hed_opencv import HEDDetector
        detector = HEDDetector()
        hed = detector(image)
        has_hed = True
    except:
        hed = np.zeros_like(gray)
        has_hed = False
    
    # 调整原图大小
    h, w = image.shape[:2]
    scale = 512 / max(h, w)
    new_h, new_w = int(h * scale), int(w * scale)
    
    image_resized = cv2.resize(image, (new_w, new_h))
    gray_resized = cv2.resize(gray, (new_w, new_h))
    canny_resized = cv2.resize(canny, (new_w, new_h))
    sobel_resized = cv2.resize(sobel, (new_w, new_h))
    hed_resized = cv2.resize(hed, (new_w, new_h)) if has_hed else np.zeros((new_h, new_w), dtype=np.uint8)
    
    # 转换为 BGR 以便拼接
    gray_bgr = cv2.cvtColor(gray_resized, cv2.COLOR_GRAY2BGR)
    canny_bgr = cv2.cvtColor(canny_resized, cv2.COLOR_GRAY2BGR)
    sobel_bgr = cv2.cvtColor(sobel_resized, cv2.COLOR_GRAY2BGR)
    hed_bgr = cv2.cvtColor(hed_resized, cv2.COLOR_GRAY2BGR)
    
    # 添加标签
    def add_label(img, text):
        img = img.copy()
        cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   1, (0, 255, 0), 2, cv2.LINE_AA)
        return img
    
    image_labeled = add_label(image_resized, "Original")
    canny_labeled = add_label(canny_bgr, "Canny")
    sobel_labeled = add_label(sobel_bgr, "Sobel")
    
    if has_hed:
        hed_labeled = add_label(hed_bgr, "HED")
        # 2x2 布局
        top_row = np.hstack([image_labeled, canny_labeled])
        bottom_row = np.hstack([sobel_labeled, hed_labeled])
    else:
        # 1x3 布局
        top_row = np.hstack([image_labeled, canny_labeled, sobel_labeled])
        bottom_row = top_row  # 占位
    
    comparison = np.vstack([top_row, bottom_row]) if has_hed else top_row
    
    cv2.imwrite(output_path, comparison)
    print(f"✅ 对比图已保存: {output_path}")


if __name__ == "__main__":
    print("="*70)
    print("自定义 HED 生成工具")
    print("="*70)
    
    if len(sys.argv) < 2:
        print("\n使用方法:")
        print(f"  python {sys.argv[0]} <图像路径> [输出目录]")
        print("\n示例:")
        print(f"  python {sys.argv[0]} test_imgs/dog.png")
        print(f"  python {sys.argv[0]} my_image.jpg my_edges")
        print("\n功能:")
        print("  - 生成多种边缘检测结果（Canny、Sobel、HED等）")
        print("  - 自动保存到指定目录")
        print("  - 可在 gradio_object_removal.py 中上传使用")
        sys.exit(1)
    
    image_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "custom_hed_outputs"
    
    if not os.path.exists(image_path):
        print(f"\n❌ 文件不存在: {image_path}")
        sys.exit(1)
    
    # 生成各种边缘图
    results = generate_hed_options(image_path, output_dir)
    
    # 生成对比图
    if results:
        comparison_path = os.path.join(output_dir, "comparison.png")
        try:
            compare_edges(image_path, comparison_path)
            print(f"\n📊 对比图: {comparison_path}")
        except Exception as e:
            print(f"\n⚠️  对比图生成失败: {e}")
    
    print(f"\n{'='*70}")
    print("完成！")
    print(f"{'='*70}\n")



