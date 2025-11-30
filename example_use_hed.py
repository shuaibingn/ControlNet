"""
HED 边缘检测器使用示例
展示多种使用场景
"""

from annotator.hed_opencv import HEDDetector
import cv2
import numpy as np


def example1_basic_usage():
    """示例1: 基本使用"""
    print("\n" + "="*60)
    print("示例 1: 基本边缘检测")
    print("="*60)

    # 1. 初始化检测器
    print("\n1. 初始化 HED 检测器...")
    detector = HEDDetector()

    # 2. 加载图像
    print("2. 加载测试图像...")
    image = cv2.imread("test_imgs/dog.png")
    if image is None:
        print("   ❌ 图像加载失败！请确保 test_imgs/dog.png 存在")
        return
    print(f"   ✅ 图像尺寸: {image.shape}")

    # 3. 提取边缘
    print("3. 提取 HED 边缘...")
    edges = detector(image)
    print(f"   ✅ 边缘图尺寸: {edges.shape}")

    # 4. 显示结果
    print("4. 显示结果...")
    cv2.imshow("Original", image)
    cv2.imshow("HED Edges", edges)
    print("   按任意键继续...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 5. 保存结果
    output_path = "output_hed_basic.png"
    cv2.imwrite(output_path, edges)
    print(f"5. ✅ 边缘图已保存: {output_path}")


def example2_controlnet_control():
    """示例2: 生成 ControlNet 控制图"""
    print("\n" + "="*60)
    print("示例 2: 为 ControlNet 准备控制图")
    print("="*60)

    # 初始化
    detector = HEDDetector()
    image = cv2.imread("test_imgs/dog.png")
    if image is None:
        print("❌ 图像加载失败！")
        return

    print(f"\n1. 输入图像: {image.shape} (BGR, uint8)")

    # 提取 HED 边缘
    print("2. 提取 HED 边缘...")
    hed_gray = detector(image)
    print(f"   边缘图: {hed_gray.shape} (灰度, uint8)")

    # 转换为 RGB 3通道
    print("3. 转换为 RGB 3通道...")
    hed_rgb = cv2.cvtColor(hed_gray, cv2.COLOR_GRAY2RGB)
    print(f"   RGB 边缘: {hed_rgb.shape}")

    # 归一化到 [0, 1]
    print("4. 归一化到 [0, 1]...")
    control = hed_rgb.astype(np.float32) / 255.0
    print(f"   控制图: {control.shape}, dtype={control.dtype}, range=[{control.min():.2f}, {control.max():.2f}]")

    # 保存可视化
    cv2.imwrite("output_hed_control.png", hed_rgb)
    print(f"\n✅ ControlNet 控制图已保存: output_hed_control.png")

    # 显示
    cv2.imshow("Original Image", image)
    cv2.imshow("HED Control Map", hed_rgb)
    print("按任意键继续...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def example3_with_mask():
    """示例3: 结合 mask 使用（图像修复场景）"""
    print("\n" + "="*60)
    print("示例 3: 结合 Mask 的图像修复场景")
    print("="*60)

    detector = HEDDetector()

    # 加载图像
    image = cv2.imread("test_imgs/dog.png")
    if image is None:
        print("❌ 图像加载失败！")
        return

    h, w = image.shape[:2]
    print(f"\n1. 加载图像: {image.shape}")

    # 创建一个简单的 mask（中心区域）
    print("2. 创建测试 mask（中心区域）...")
    mask = np.zeros((h, w), dtype=np.float32)
    center_x, center_y = w // 2, h // 2
    radius = min(w, h) // 4
    cv2.circle(mask, (center_x, center_y), radius, 1.0, -1)
    print(f"   Mask 尺寸: {mask.shape}")

    # 提取 HED 边缘
    print("3. 提取 HED 边缘...")
    hed_full = detector(image)

    # 过滤 mask 区域的边缘
    print("4. 过滤 mask 区域...")
    hed_masked = (hed_full.astype(np.float32) / 255.0) * mask
    hed_masked = (hed_masked * 255).astype(np.uint8)
    print(f"   过滤后的边缘: {hed_masked.shape}")

    # 可视化
    mask_vis = (mask * 255).astype(np.uint8)
    mask_colored = cv2.applyColorMap(mask_vis, cv2.COLORMAP_JET)

    cv2.imshow("1. Original Image", image)
    cv2.imshow("2. Mask", mask_vis)
    cv2.imshow("3. Full HED Edges", hed_full)
    cv2.imshow("4. Masked HED Edges", hed_masked)

    # 保存
    cv2.imwrite("output_hed_with_mask_original.png", image)
    cv2.imwrite("output_hed_with_mask_edges.png", hed_masked)

    print("\n✅ 结果已保存:")
    print("   - output_hed_with_mask_original.png")
    print("   - output_hed_with_mask_edges.png")
    print("\n按任意键继续...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def example4_compare_canny():
    """示例4: 对比 HED 和 Canny"""
    print("\n" + "="*60)
    print("示例 4: HED vs Canny 边缘检测对比")
    print("="*60)

    detector = HEDDetector()
    image = cv2.imread("test_imgs/dog.png")
    if image is None:
        print("❌ 图像加载失败！")
        return

    print(f"\n1. 输入图像: {image.shape}")

    # HED 边缘检测
    print("2. 执行 HED 边缘检测...")
    hed_edges = detector(image)

    # Canny 边缘检测
    print("3. 执行 Canny 边缘检测...")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    canny_edges = cv2.Canny(blurred, 30, 150)

    # 对比显示
    print("4. 对比显示...")
    print("\n特点对比:")
    print("  HED:")
    print("    ✅ 无需调参")
    print("    ✅ 边缘连续")
    print("    ✅ 保留更多细节")
    print("  Canny:")
    print("    ⚠️  需要调整阈值")
    print("    ⚠️  边缘可能断裂")
    print("    ✅ 速度快")

    # 并排显示
    comparison = np.hstack([
        cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(hed_edges, cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(canny_edges, cv2.COLOR_GRAY2BGR)
    ])

    cv2.imshow("Comparison: Original | HED | Canny", comparison)
    cv2.imwrite("output_hed_vs_canny.png", comparison)

    print("\n✅ 对比图已保存: output_hed_vs_canny.png")
    print("按任意键继续...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def example5_advanced_processing():
    """示例5: 高级边缘处理"""
    print("\n" + "="*60)
    print("示例 5: 高级边缘处理技巧")
    print("="*60)

    detector = HEDDetector()
    image = cv2.imread("test_imgs/dog.png")
    if image is None:
        print("❌ 图像加载失败！")
        return

    # 基础边缘
    print("\n1. 提取基础 HED 边缘...")
    edges_base = detector(image)

    # 增强边缘
    print("2. 增强边缘强度...")
    edges_enhanced = cv2.convertScaleAbs(edges_base, alpha=1.5, beta=0)

    # 柔化边缘
    print("3. 柔化边缘...")
    edges_soft = cv2.convertScaleAbs(edges_base, alpha=0.6, beta=0)

    # 二值化
    print("4. 二值化边缘...")
    _, edges_binary = cv2.threshold(edges_base, 127, 255, cv2.THRESH_BINARY)

    # 形态学处理 - 连接断裂边缘
    print("5. 形态学闭运算（连接边缘）...")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edges_closed = cv2.morphologyEx(edges_base, cv2.MORPH_CLOSE, kernel)

    # 去噪
    print("6. 去除小噪声...")
    edges_clean = cv2.morphologyEx(edges_base, cv2.MORPH_OPEN, kernel)

    # 显示所有结果
    results = {
        "1. Original Edges": edges_base,
        "2. Enhanced": edges_enhanced,
        "3. Soft": edges_soft,
        "4. Binary": edges_binary,
        "5. Closed": edges_closed,
        "6. Clean": edges_clean
    }

    print("\n结果:")
    for name, img in results.items():
        cv2.imshow(name, img)
        output_name = f"output_advanced_{name.split('.')[1].strip().lower()}.png"
        cv2.imwrite(output_name, img)
        print(f"  ✅ {output_name}")

    print("\n按任意键继续...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def main():
    """主函数 - 运行所有示例"""
    print("="*60)
    print("HED 边缘检测器使用示例合集")
    print("="*60)
    print("\n本示例将演示:")
    print("  1. 基本边缘检测")
    print("  2. 为 ControlNet 准备控制图")
    print("  3. 结合 Mask 的图像修复")
    print("  4. HED vs Canny 对比")
    print("  5. 高级边缘处理")

    try:
        # 运行所有示例
        example1_basic_usage()
        example2_controlnet_control()
        example3_with_mask()
        example4_compare_canny()
        example5_advanced_processing()

        print("\n" + "="*60)
        print("✅ 所有示例运行完成！")
        print("="*60)
        print("\n生成的文件:")
        print("  - output_hed_basic.png")
        print("  - output_hed_control.png")
        print("  - output_hed_with_mask_*.png")
        print("  - output_hed_vs_canny.png")
        print("  - output_advanced_*.png")

    except Exception as e:
        print(f"\n❌ 错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
