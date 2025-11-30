"""
测试自定义 HED 是否被正确使用
"""

import cv2
import numpy as np

# 创建一个测试用的自定义 HED 图
def create_test_hed(size=512):
    """
    创建一个容易识别的测试 HED 图
    在中心画一个白色的 X 形状
    """
    hed = np.zeros((size, size), dtype=np.uint8)
    
    # 画对角线 X
    for i in range(size):
        # 左上到右下
        cv2.line(hed, (i, i), (i, i), 255, 5)
        # 右上到左下
        cv2.line(hed, (i, size-1-i), (i, size-1-i), 255, 5)
    
    # 画一个矩形边框
    cv2.rectangle(hed, (100, 100), (size-100, size-100), 255, 3)
    
    # 在中心画一个圆
    cv2.circle(hed, (size//2, size//2), 50, 255, 3)
    
    return hed


def verify_custom_hed():
    """
    验证自定义 HED 功能
    """
    print("="*70)
    print("自定义 HED 使用验证工具")
    print("="*70)
    
    print("\n1. 创建测试 HED 图...")
    test_hed = create_test_hed(512)
    
    # 保存测试 HED
    test_path = "test_custom_hed_pattern.png"
    cv2.imwrite(test_path, test_hed)
    print(f"   ✅ 已保存测试 HED: {test_path}")
    print(f"   ℹ️  这是一个特殊的图案（X + 矩形 + 圆）")
    print(f"   ℹ️  如果修复结果中看到这个图案的影响，说明自定义 HED 生效了")
    
    print("\n2. 创建测试图像...")
    # 创建一个彩色测试图像
    test_image = np.ones((512, 512, 3), dtype=np.uint8) * 128  # 灰色背景
    
    # 画一些彩色图案
    cv2.rectangle(test_image, (150, 150), (350, 350), (0, 255, 0), -1)  # 绿色矩形
    cv2.circle(test_image, (256, 256), 80, (255, 0, 0), -1)  # 蓝色圆
    
    test_image_path = "test_input_image.png"
    cv2.imwrite(test_image_path, test_image)
    print(f"   ✅ 已保存测试图像: {test_image_path}")
    
    print("\n3. 创建测试 mask...")
    # 创建一个中心区域的 mask（要修复的区域）
    test_mask = np.zeros((512, 512), dtype=np.uint8)
    cv2.circle(test_mask, (256, 256), 100, 255, -1)  # 中心圆形区域需要修复
    
    test_mask_path = "test_mask.png"
    cv2.imwrite(test_mask_path, test_mask)
    print(f"   ✅ 已保存测试 mask: {test_mask_path}")
    print(f"   ℹ️  中心圆形区域标记为需要修复")
    
    print("\n" + "="*70)
    print("测试文件准备完成！")
    print("="*70)
    
    print("\n📋 验证步骤:")
    print(f"   1. 运行: python gradio_object_removal.py")
    print(f"   2. 上传图像: {test_image_path}")
    print(f"   3. 手动创建一个 mask（或点击中心区域）")
    print(f"   4. 勾选「使用自定义 HED 图」")
    print(f"   5. 上传: {test_path}")
    print(f"   6. 点击「开始修复」")
    print(f"   7. 查看 HED控制图 输出")
    
    print(f"\n✅ 验证成功的标志:")
    print(f"   - HED 控制图中应该能看到清晰的 X 形状、矩形和圆形")
    print(f"   - 状态栏显示: HED来源: 自定义HED")
    print(f"   - 终端输出: 使用自定义 HED 图")
    print(f"   - 终端输出: 💡 使用完整的自定义 HED（不进行 mask 过滤）")
    
    print(f"\n❌ 如果看不到 X 图案:")
    print(f"   - 说明自定义 HED 没有被使用")
    print(f"   - 检查是否勾选了「使用自定义 HED 图」")
    print(f"   - 检查是否上传了 HED 图片")
    
    print("\n" + "="*70)
    
    # 创建对比图
    print("\n4. 创建可视化对比图...")
    
    # 原图、mask、自定义HED 并排显示
    test_image_small = cv2.resize(test_image, (300, 300))
    test_mask_colored = cv2.applyColorMap(test_mask, cv2.COLORMAP_JET)
    test_mask_colored = cv2.resize(test_mask_colored, (300, 300))
    test_hed_colored = cv2.cvtColor(test_hed, cv2.COLOR_GRAY2BGR)
    test_hed_colored = cv2.resize(test_hed_colored, (300, 300))
    
    # 添加标签
    def add_label(img, text):
        img = img.copy()
        cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.8, (0, 255, 0), 2, cv2.LINE_AA)
        return img
    
    test_image_labeled = add_label(test_image_small, "Input Image")
    test_mask_labeled = add_label(test_mask_colored, "Mask (to inpaint)")
    test_hed_labeled = add_label(test_hed_colored, "Custom HED (X pattern)")
    
    comparison = np.hstack([test_image_labeled, test_mask_labeled, test_hed_labeled])
    comparison_path = "test_comparison.png"
    cv2.imwrite(comparison_path, comparison)
    
    print(f"   ✅ 已保存对比图: {comparison_path}")
    print(f"   ℹ️  这张图片显示了测试的三个输入")
    
    print("\n" + "="*70)
    print("完成！现在可以开始测试了")
    print("="*70)
    
    return {
        "input_image": test_image_path,
        "mask": test_mask_path,
        "custom_hed": test_path,
        "comparison": comparison_path
    }


if __name__ == "__main__":
    files = verify_custom_hed()
    
    print("\n📁 生成的文件:")
    for name, path in files.items():
        print(f"   • {name:15s}: {path}")



