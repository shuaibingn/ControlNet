"""
创建测试数据：生成 masked_img 和 mask

使用方法:
  python create_test_data.py --input image.png --output_dir test_data
  python create_test_data.py --input image.png --mask_type center --mask_ratio 0.4
"""

import argparse
import numpy as np
from PIL import Image, ImageDraw
import os


def create_center_mask(width, height, mask_ratio=0.3):
    """创建中心矩形掩码"""
    mask = Image.new('L', (width, height), 255)  # 全白（保留）
    draw = ImageDraw.Draw(mask)
    
    # 计算中心矩形
    margin_w = int(width * (1 - mask_ratio) / 2)
    margin_h = int(height * (1 - mask_ratio) / 2)
    
    x1, y1 = margin_w, margin_h
    x2, y2 = width - margin_w, height - margin_h
    
    # 绘制黑色矩形（修复区域）
    draw.rectangle([x1, y1, x2, y2], fill=0)
    
    return mask


def create_random_mask(width, height, num_strokes=5, stroke_width=50):
    """创建随机涂抹掩码"""
    mask = Image.new('L', (width, height), 255)  # 全白（保留）
    draw = ImageDraw.Draw(mask)
    
    for _ in range(num_strokes):
        # 随机起点和终点
        x1 = np.random.randint(0, width)
        y1 = np.random.randint(0, height)
        x2 = np.random.randint(0, width)
        y2 = np.random.randint(0, height)
        
        # 绘制黑色线条（修复区域）
        draw.line([x1, y1, x2, y2], fill=0, width=stroke_width)
    
    return mask


def create_left_half_mask(width, height):
    """创建左半部分掩码"""
    mask = Image.new('L', (width, height), 255)  # 全白（保留）
    draw = ImageDraw.Draw(mask)
    
    # 左半部分黑色（修复）
    draw.rectangle([0, 0, width // 2, height], fill=0)
    
    return mask


def create_bottom_half_mask(width, height):
    """创建下半部分掩码（用于图像扩展）"""
    mask = Image.new('L', (width, height), 255)  # 全白（保留）
    draw = ImageDraw.Draw(mask)
    
    # 下半部分黑色（修复）
    draw.rectangle([0, height // 2, width, height], fill=0)
    
    return mask


def create_circular_mask(width, height, radius_ratio=0.25):
    """创建圆形掩码"""
    mask = Image.new('L', (width, height), 255)  # 全白（保留）
    draw = ImageDraw.Draw(mask)
    
    # 中心圆形
    center_x, center_y = width // 2, height // 2
    radius = int(min(width, height) * radius_ratio)
    
    x1, y1 = center_x - radius, center_y - radius
    x2, y2 = center_x + radius, center_y + radius
    
    # 绘制黑色圆形（修复区域）
    draw.ellipse([x1, y1, x2, y2], fill=0)
    
    return mask


def apply_mask_to_image(img, mask, fill_color=(128, 128, 128)):
    """将掩码应用到图像，生成 masked_img"""
    img_array = np.array(img)
    mask_array = np.array(mask) / 255.0  # 归一化到 [0, 1]
    
    # 创建 masked_img
    masked_array = img_array.copy()
    
    # 在修复区域（mask=0）填充指定颜色
    for c in range(3):
        masked_array[:, :, c] = (
            img_array[:, :, c] * mask_array + 
            fill_color[c] * (1 - mask_array)
        )
    
    return Image.fromarray(masked_array.astype(np.uint8))


def main():
    parser = argparse.ArgumentParser(description='创建测试数据')
    
    # 输入输出
    parser.add_argument('--input', type=str, required=True, help='输入图像路径')
    parser.add_argument('--output_dir', type=str, default='./test_data', help='输出目录')
    
    # 掩码类型
    parser.add_argument('--mask_type', type=str, default='center',
                        choices=['center', 'random', 'left', 'bottom', 'circle'],
                        help='掩码类型')
    
    # 掩码参数
    parser.add_argument('--mask_ratio', type=float, default=0.4,
                        help='中心掩码的比例（0-1）')
    parser.add_argument('--num_strokes', type=int, default=5,
                        help='随机掩码的笔画数')
    parser.add_argument('--stroke_width', type=int, default=50,
                        help='随机掩码的笔画宽度')
    parser.add_argument('--radius_ratio', type=float, default=0.25,
                        help='圆形掩码的半径比例')
    
    # 填充颜色
    parser.add_argument('--fill_color', type=str, default='128,128,128',
                        help='修复区域的填充颜色 (R,G,B)')
    
    # 图像尺寸
    parser.add_argument('--resize', type=int, default=None,
                        help='调整图像尺寸（可选）')
    
    args = parser.parse_args()
    
    # 解析填充颜色
    fill_color = tuple(map(int, args.fill_color.split(',')))
    
    print("\n" + "="*60)
    print("创建测试数据")
    print("="*60)
    print(f"\n配置:")
    print(f"  输入图像: {args.input}")
    print(f"  输出目录: {args.output_dir}")
    print(f"  掩码类型: {args.mask_type}")
    print(f"  填充颜色: RGB{fill_color}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载图像
    print(f"\n1. 加载图像...")
    img = Image.open(args.input).convert('RGB')
    
    # 调整尺寸
    if args.resize:
        img = img.resize((args.resize, args.resize))
        print(f"  调整尺寸: {args.resize}x{args.resize}")
    
    width, height = img.size
    print(f"  图像尺寸: {width}x{height}")
    
    # 创建掩码
    print(f"\n2. 创建掩码 (类型: {args.mask_type})...")
    
    if args.mask_type == 'center':
        mask = create_center_mask(width, height, args.mask_ratio)
        print(f"  中心矩形，比例: {args.mask_ratio}")
        
    elif args.mask_type == 'random':
        mask = create_random_mask(width, height, args.num_strokes, args.stroke_width)
        print(f"  随机涂抹，笔画数: {args.num_strokes}，宽度: {args.stroke_width}")
        
    elif args.mask_type == 'left':
        mask = create_left_half_mask(width, height)
        print(f"  左半部分")
        
    elif args.mask_type == 'bottom':
        mask = create_bottom_half_mask(width, height)
        print(f"  下半部分")
        
    elif args.mask_type == 'circle':
        mask = create_circular_mask(width, height, args.radius_ratio)
        print(f"  圆形，半径比例: {args.radius_ratio}")
    
    # 计算修复区域比例
    mask_array = np.array(mask)
    inpaint_ratio = (mask_array == 0).mean()
    print(f"  修复区域比例: {inpaint_ratio:.2%}")
    
    # 应用掩码到图像
    print(f"\n3. 生成 masked_img...")
    masked_img = apply_mask_to_image(img, mask, fill_color)
    
    # 保存结果
    print(f"\n4. 保存结果...")
    
    # 文件名
    basename = os.path.splitext(os.path.basename(args.input))[0]
    
    original_path = os.path.join(args.output_dir, f'{basename}_original.png')
    mask_path = os.path.join(args.output_dir, f'{basename}_mask.png')
    masked_path = os.path.join(args.output_dir, f'{basename}_masked.png')
    
    img.save(original_path)
    mask.save(mask_path)
    masked_img.save(masked_path)
    
    print(f"  原始图像: {original_path}")
    print(f"  掩码: {mask_path}")
    print(f"  Masked图像: {masked_path}")
    
    # 生成运行命令
    print("\n" + "="*60)
    print("✅ 测试数据创建完成！")
    print("="*60)
    print(f"\n现在可以运行修复脚本:")
    print(f"\npython inpaint_simple.py \\")
    print(f"    --masked_img {masked_path} \\")
    print(f"    --mask {mask_path} \\")
    print(f"    --prompt 'your prompt here'")
    print()


if __name__ == '__main__':
    main()

