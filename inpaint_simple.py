"""
简单的 ControlNet 图像修复脚本

输入：
  - masked_img: 已被遮挡的图像（遮挡区域可以是任何颜色）
  - mask: 掩码图像（白色=保留，黑色=修复）
  - prompt: 可选的文本提示

支持的控制类型：
  - hed: HED 软边缘（推荐，最自然）⭐⭐⭐⭐⭐
  - canny: Canny 硬边缘
  - depth: 深度图
  - scribble: 简化边缘
  - none: 无控制（纯文本引导）⭐⭐⭐⭐⭐

使用方法：
  python inpaint_simple.py --masked_img path/to/masked.png --mask path/to/mask.png
  python inpaint_simple.py --masked_img masked.png --mask mask.png --control_type hed
  python inpaint_simple.py --masked_img masked.png --mask mask.png --control_type none
"""

import os
import argparse
import torch
import numpy as np
from PIL import Image
import cv2
from cldm.model import create_model, load_state_dict
from cldm.ddim_hacked import DDIMSampler
from pytorch_lightning import seed_everything
import time


def load_image(path, size=512):
    """加载并预处理图像到 [-1, 1] 范围"""
    img = Image.open(path).convert('RGB')
    img = img.resize((size, size))
    img = np.array(img).astype(np.float32) / 127.5 - 1.0
    return img


def load_mask(path, size=512):
    """加载掩码图像

    返回二值掩码：1=保留区域，0=修复区域
    """
    mask = Image.open(path).convert('L')  # 转为灰度图
    mask = mask.resize((size, size))
    mask = np.array(mask).astype(np.float32) / 255.0

    # 二值化：> 0.5 为保留区域
    mask = (mask > 0.5).astype(np.float32)

    return mask


def reconstruct_original(masked_img, mask):
    """
    从 masked_img 和 mask 重建原始图像

    在遮挡区域填充灰色（用于提取控制条件）
    """
    # masked_img 范围 [-1, 1]
    # mask: 1=保留, 0=修复

    # 在修复区域填充中性灰色
    reconstructed = masked_img.copy()
    # 将 mask 扩展到 3 通道
    mask_3ch = np.stack([mask, mask, mask], axis=-1)

    # 在修复区域填充 0（灰色）
    reconstructed = reconstructed * mask_3ch

    return reconstructed


def save_result(img, path):
    """保存结果图像"""
    if isinstance(img, torch.Tensor):
        img = img.cpu().numpy()
    img = ((img + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    if img.ndim == 4:
        img = img[0]
    if img.shape[0] == 3:
        img = np.transpose(img, (1, 2, 0))
    Image.fromarray(img).save(path)
    print(f"  保存: {path}")


def extract_canny(img_uint8, low=100, high=200):
    """提取 Canny 边缘"""
    return cv2.Canny(img_uint8, low, high)


def extract_hed(img_uint8):
    """提取 HED 软边缘"""
    try:
        from annotator.hed import HEDdetector
        apply_hed = HEDdetector()
        hed = apply_hed(img_uint8)
        return hed
    except Exception as e:
        print(f"  ⚠️ HED 检测器加载失败: {e}")
        print(f"  回退使用 Canny 边缘")
        return extract_canny(img_uint8)


def extract_depth(img_uint8):
    """提取深度图"""
    try:
        from annotator.midas import MidasDetector
        apply_midas = MidasDetector()
        depth = apply_midas(img_uint8)
        return depth
    except Exception as e:
        print(f"  ⚠️ Midas 深度检测器加载失败: {e}")
        print(f"  回退使用 Canny 边缘")
        return extract_canny(img_uint8)


def extract_scribble(img_uint8):
    """提取 Scribble（简化边缘）"""
    try:
        from annotator.hed import HEDdetector
        apply_hed = HEDdetector()
        hed = apply_hed(img_uint8)
        # 简化处理：缩小再放大
        h, w = hed.shape[:2]
        scribble = cv2.resize(hed, (w//2, h//2))
        scribble = cv2.resize(scribble, (w, h))
        return scribble
    except Exception as e:
        print(f"  ⚠️ Scribble 生成失败: {e}")
        print(f"  回退使用 Canny 边缘")
        return extract_canny(img_uint8)


def get_model_path(control_type):
    """根据控制类型获取模型路径"""
    model_map = {
        'canny': './models/control_sd15_canny.pth',
        'hed': './models/control_sd15_hed.pth',
        'depth': './models/control_sd15_depth.pth',
        'scribble': './models/control_sd15_scribble.pth',
        'none': './models/control_sd15_canny.pth',  # 无控制时也需要加载一个模型
    }
    return model_map.get(control_type, model_map['canny'])


def main():
    # ==================== 解析参数 ====================
    parser = argparse.ArgumentParser(description='ControlNet 图像修复')
    parser.add_argument('--masked_img', type=str, required=True, help='已遮挡的图像路径')
    parser.add_argument('--mask', type=str, required=True, help='掩码图像路径（白色=保留，黑色=修复）')
    parser.add_argument('--prompt', type=str, default='high quality, detailed', help='文本提示（可选）')
    parser.add_argument('--output', type=str, default=None, help='输出路径（默认：自动生成）')
    parser.add_argument('--output_dir', type=str, default='./inpaint_results', help='输出目录')

    # 控制类型参数
    parser.add_argument('--control_type', type=str, default='hed',
                        choices=['hed', 'canny', 'depth', 'scribble', 'none'],
                        help='控制类型：hed(推荐), canny, depth, scribble, none')

    # 模型参数（可选，自动根据 control_type 选择）
    parser.add_argument('--model', type=str, default=None,
                        help='ControlNet 模型路径（可选，默认根据 control_type 自动选择）')
    parser.add_argument('--config', type=str, default='./models/cldm_v15.yaml',
                        help='模型配置文件')

    # 采样参数
    parser.add_argument('--steps', type=int, default=50, help='DDIM 采样步数（推荐：50）')
    parser.add_argument('--cfg_scale', type=float, default=9.0, help='CFG 引导强度（推荐：7-12）')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--image_size', type=int, default=512, help='图像尺寸')

    # Canny 特定参数
    parser.add_argument('--canny_low', type=int, default=100, help='Canny 低阈值')
    parser.add_argument('--canny_high', type=int, default=200, help='Canny 高阈值')

    args = parser.parse_args()

    # 自动选择模型路径
    if args.model is None:
        args.model = get_model_path(args.control_type)

    # ==================== 打印配置 ====================
    print("\n" + "="*70)
    print("ControlNet 图像修复")
    print("="*70)
    print(f"\n配置:")
    print(f"  输入图像: {args.masked_img}")
    print(f"  掩码: {args.mask}")
    print(f"  文本提示: {args.prompt}")
    print(f"  控制类型: {args.control_type.upper()}")
    print(f"  采样步数: {args.steps}")
    print(f"  CFG Scale: {args.cfg_scale}")
    print(f"  随机种子: {args.seed}")
    print(f"  图像尺寸: {args.image_size}x{args.image_size}")

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # ==================== 加载模型 ====================
    print(f"\n1. 加载模型...")
    print(f"  配置: {args.config}")
    print(f"  权重: {args.model}")

    model = create_model(args.config).cpu()
    model.load_state_dict(load_state_dict(args.model, location='cuda'))
    model = model.cuda()
    sampler = DDIMSampler(model)

    print("  ✅ 模型加载完成")

    # ==================== 加载输入 ====================
    print(f"\n2. 加载输入数据...")

    # 加载 masked_img 和 mask
    masked_img = load_image(args.masked_img, args.image_size)
    mask = load_mask(args.mask, args.image_size)

    print(f"  图像形状: {masked_img.shape}")
    print(f"  掩码形状: {mask.shape}")
    print(f"  修复区域比例: {(mask == 0).mean():.2%}")

    # 重建原始图像（用于提取控制条件）
    original_img = reconstruct_original(masked_img, mask)

    # ==================== 提取控制条件 ====================
    if args.control_type == 'none':
        print(f"\n3. 跳过控制条件（仅使用文本引导）⭐")
        control = np.zeros_like(masked_img)
        control_output = None

    else:
        print(f"\n3. 提取 {args.control_type.upper()} 控制条件...")

        # ⚠️ 关键修复：在提取控制条件前，预处理输入图像
        # 使用高斯模糊扩展已知区域到修复区域，避免检测到边界
        img_uint8 = ((masked_img + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

        # 创建一个处理后的图像用于边缘检测
        # 对修复区域进行修复（简单的模糊填充），避免产生虚假边缘
        mask_binary = (mask > 0.5).astype(np.uint8)
        mask_dilated = cv2.dilate(mask_binary, np.ones((15, 15), np.uint8), iterations=1)  # 扩展mask

        # 使用 inpaint 简单填充修复区域，避免黑洞
        img_for_detection = img_uint8.copy()
        if mask_binary.sum() < mask_binary.size:  # 如果有修复区域
            # 用 OpenCV 的 inpaint 快速填充（避免黑色边界）
            inpaint_mask = (1 - mask_binary) * 255
            img_for_detection = cv2.inpaint(img_uint8, inpaint_mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)

        print(f"  ✅ 已预处理输入图像，避免修复区域边界被检测")

        # 保存预处理后的图像（用于调试）
        preprocess_path = os.path.join(args.output_dir, 'preprocessed_for_detection.png')
        Image.fromarray(img_for_detection).save(preprocess_path)
        print(f"  保存预处理图像: {preprocess_path}")

        # 根据控制类型提取特征
        if args.control_type == 'canny':
            print(f"  使用 Canny 边缘检测 (阈值: {args.canny_low}, {args.canny_high})")
            control_output = extract_canny(img_for_detection, args.canny_low, args.canny_high)

        elif args.control_type == 'hed':
            print(f"  使用 HED 软边缘检测（推荐）⭐")
            control_output = extract_hed(img_for_detection)  # 使用预处理后的图像

        elif args.control_type == 'depth':
            print(f"  使用 Midas 深度估计")
            control_output = extract_depth(img_for_detection)  # 使用预处理后的图像

        elif args.control_type == 'scribble':
            print(f"  使用 Scribble 简化边缘")
            control_output = extract_scribble(img_for_detection)  # 使用预处理后的图像

        # 在修复区域，将控制信息设为0（移除修复区域的控制信息）
        # 这样 ControlNet 只会参考周围的结构
        if control_output.ndim == 2:  # 灰度图
            mask_uint8 = (mask * 255).astype(np.uint8)
            control_output_filtered = (control_output.astype(np.float32) / 255.0) * mask
            control_output_filtered = (control_output_filtered * 255).astype(np.uint8)
        else:  # 彩色图
            mask_3ch = np.stack([mask, mask, mask], axis=-1)
            control_output_filtered = (control_output.astype(np.float32) / 255.0) * mask_3ch
            control_output_filtered = (control_output_filtered * 255).astype(np.uint8)

        # 转换为 3 通道控制信号
        if control_output_filtered.ndim == 2:
            control = np.stack([control_output_filtered] * 3, axis=-1).astype(np.float32) / 255.0
        else:
            control = control_output_filtered.astype(np.float32) / 255.0

        print(f"  ✅ {args.control_type.upper()} 提取完成")
        print(f"  ⚠️ 已移除修复区域的控制信息，只保留周围上下文")

        # 保存控制图
        control_path = os.path.join(args.output_dir, f'{args.control_type}_control.png')
        if control_output_filtered.ndim == 2:
            Image.fromarray(control_output_filtered).save(control_path)
        else:
            Image.fromarray(control_output_filtered).save(control_path)
        print(f"  保存控制图: {control_path}")

        # 同时保存未过滤的版本（用于对比）
        control_full_path = os.path.join(args.output_dir, f'{args.control_type}_control_full.png')
        if control_output.ndim == 2:
            Image.fromarray(control_output).save(control_full_path)
        else:
            Image.fromarray(control_output).save(control_full_path)
        print(f"  保存完整控制图: {control_full_path}")

    # ==================== 转换为张量 ====================
    print(f"\n4. 准备张量...")

    # 使用 masked_img 作为原始图像
    img_tensor = torch.from_numpy(masked_img).float().cuda()
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)

    mask_tensor = torch.from_numpy(mask).float().cuda()
    mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

    control_tensor = torch.from_numpy(control).float().cuda()
    control_tensor = control_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)

    print(f"  图像张量: {img_tensor.shape}")
    print(f"  掩码张量: {mask_tensor.shape}")
    print(f"  控制张量: {control_tensor.shape}")

    # ==================== 编码到潜在空间 ====================
    print(f"\n5. 编码到潜在空间...")

    with torch.no_grad():
        # 编码图像
        encoder_posterior = model.encode_first_stage(img_tensor)
        x0_latent = model.get_first_stage_encoding(encoder_posterior)

        # 缩放掩码到潜在空间
        mask_latent = torch.nn.functional.interpolate(
            mask_tensor,
            size=(args.image_size // 8, args.image_size // 8),
            mode='nearest'
        )
        # 扩展到 4 通道
        mask_latent = mask_latent.repeat(1, x0_latent.shape[1], 1, 1)

    print(f"  潜在空间形状: {x0_latent.shape}")
    print(f"  掩码潜在空间形状: {mask_latent.shape}")

    # ==================== 准备条件 ====================
    print(f"\n6. 准备条件...")

    # 文本条件
    text_embedding = model.get_learned_conditioning([args.prompt])
    unconditional_embedding = model.get_learned_conditioning([""])

    # 设置 ControlNet 强度
    control_strength = 0.0 if args.control_type == 'none' else 1.0
    model.control_scales = [control_strength] * 13

    # 构建条件字典
    cond = {
        "c_concat": [control_tensor],
        "c_crossattn": [text_embedding]
    }
    un_cond = {
        "c_concat": [control_tensor],
        "c_crossattn": [unconditional_embedding]
    }

    print(f"  文本提示: '{args.prompt}'")
    print(f"  控制类型: {args.control_type}")
    print(f"  控制强度: {control_strength}")

    # ==================== DDIM 采样 ====================
    print(f"\n7. 开始 DDIM 采样...")
    print(f"  步数: {args.steps}")
    print(f"  CFG Scale: {args.cfg_scale}")

    seed_everything(args.seed)
    start_time = time.time()

    try:
        with torch.no_grad():
            samples, _ = sampler.sample(
                S=args.steps,
                batch_size=1,
                shape=(4, args.image_size // 8, args.image_size // 8),
                conditioning=cond,
                mask=mask_latent,
                x0=x0_latent,
                unconditional_conditioning=un_cond,
                unconditional_guidance_scale=args.cfg_scale,
                verbose=True,
            )

            # 解码
            x_samples = model.decode_first_stage(samples)

        elapsed = time.time() - start_time
        print(f"\n  ✅ 采样完成！耗时: {elapsed:.2f} 秒")

    except Exception as e:
        print(f"\n  ❌ 采样失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # ==================== 保存结果 ====================
    print(f"\n8. 保存结果...")

    # 确定输出路径
    if args.output:
        result_path = args.output
    else:
        # 自动生成文件名
        import os.path as osp
        basename = osp.splitext(osp.basename(args.masked_img))[0]
        result_path = os.path.join(args.output_dir, f'{basename}_inpainted.png')

    save_result(x_samples, result_path)

    # 保存中间结果
    masked_path = os.path.join(args.output_dir, 'input_masked.png')
    mask_path = os.path.join(args.output_dir, 'input_mask.png')

    save_result(img_tensor, masked_path)
    Image.fromarray((mask * 255).astype(np.uint8)).save(mask_path)

    print(f"  保存掩码: {mask_path}")

    # ==================== 完成 ====================
    print("\n" + "="*70)
    print("✅ 修复完成！")
    print("="*70)
    print(f"\n结果保存在:")
    print(f"  主结果: {result_path}")
    print(f"  输入图像: {masked_path}")
    print(f"  输入掩码: {mask_path}")
    if args.control_type != 'none':
        print(f"  控制图: {os.path.join(args.output_dir, f'{args.control_type}_control.png')}")
        print(f"  完整控制图: {os.path.join(args.output_dir, f'{args.control_type}_control_full.png')}")
    print(f"\n控制类型: {args.control_type.upper()}")
    print(f"总耗时: {elapsed:.2f} 秒")
    print()


if __name__ == '__main__':
    main()
