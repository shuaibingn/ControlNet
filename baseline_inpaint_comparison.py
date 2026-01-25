"""
基线对比实验脚本 - 标准 DDIM Inpainting vs 本文方法

================================================================================
实验设计说明
================================================================================

本脚本用于对比实验，比较以下方法的效果：

1. 【Baseline】标准 DDIM Inpainting
   - 硬边界 Mask（二值 0/1）
   - 无缓冲区边缘过滤
   - 无平滑噪声机制

2. 【Ours-Buffer】本文方法（缓冲区边缘过滤）
   - 硬边界 Mask
   - 启用缓冲区边缘过滤（删除被擦物体的 HED 边缘）

3. 【Ours-Smooth】本文方法（平滑噪声机制）
   - 空间变化强度 Mask（连续 0~1）
   - 启用缓冲区边缘过滤
   - 启用平滑噪声过渡

================================================================================
使用方法
================================================================================

# 命令行运行（单张图片对比）
python baseline_inpaint_comparison.py --image test.png --mask mask.png

# 启动 Gradio 界面
python baseline_inpaint_comparison.py --gradio

# 批量实验
python baseline_inpaint_comparison.py --batch --input_dir ./test_images --output_dir ./results

================================================================================
"""

import argparse
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from pytorch_lightning import seed_everything
from tqdm import tqdm

# 本地模块导入
from annotator.hed_opencv import HEDDetector
from cldm.model import create_model, load_state_dict
from cldm.ddim_hacked import DDIMSampler
from soft_mask_utils import SpatialVaryingStrengthSampler


# ==================== 全局配置 ====================
MODEL_CONFIG = './models/cldm_v15.yaml'
MODEL_WEIGHT = './models/control_sd15_hed.pth'
IMAGE_SIZE = 512
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ==================== 模型加载（延迟加载） ====================
_model = None
_ddim_sampler = None
_spatial_sampler = None
_hed_detector = None


def load_models():
    """延迟加载模型，避免导入时就加载"""
    global _model, _ddim_sampler, _spatial_sampler, _hed_detector

    if _model is not None:
        return _model, _ddim_sampler, _spatial_sampler, _hed_detector

    print("=" * 60)
    print("加载模型...")
    print("=" * 60)

    # ControlNet 模型
    print("  [1/3] 加载 ControlNet HED...")
    _model = create_model(MODEL_CONFIG).cpu()
    _model.load_state_dict(load_state_dict(MODEL_WEIGHT, location=DEVICE))
    _model = _model.to(DEVICE)

    # 采样器
    print("  [2/3] 初始化采样器...")
    _ddim_sampler = DDIMSampler(_model)
    _spatial_sampler = SpatialVaryingStrengthSampler(_ddim_sampler)

    # HED 检测器
    print("  [3/3] 加载 HED 检测器...")
    _hed_detector = HEDDetector()

    print("✅ 模型加载完成！")
    print("=" * 60)

    return _model, _ddim_sampler, _spatial_sampler, _hed_detector


# ==================== 核心函数 ====================

def extract_hed(img_uint8, hed_detector):
    """提取 HED 边缘"""
    return hed_detector(img_uint8)


def preprocess_image(image, mask):
    """
    预处理图像和 mask

    Args:
        image: numpy (H, W, 3), uint8, RGB
        mask: numpy (H, W), float, 1=保留, 0=生成

    Returns:
        img_resized: (512, 512, 3)
        mask_resized: (512, 512)
    """
    # 缩放图像
    img_resized = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LANCZOS4)

    # 缩放 mask
    mask_resized = cv2.resize(mask.astype(np.float32), (IMAGE_SIZE, IMAGE_SIZE),
                              interpolation=cv2.INTER_NEAREST)

    return img_resized, mask_resized


def inpaint_baseline(image, mask, prompt, steps, cfg_scale, seed,
                     model, ddim_sampler, hed_detector):
    """
    【Baseline】标准 DDIM Inpainting

    - 硬边界 Mask
    - 不过滤 HED 边缘（保留被删物体的边缘）
    - 使用标准 DDIM 采样
    """
    # 图像归一化
    img_normalized = image.astype(np.float32) / 127.5 - 1.0

    # 提取 HED（不过滤，包含被删物体的边缘）
    hed_map = extract_hed(image, hed_detector)

    # 转换为控制信号
    control = np.stack([hed_map] * 3, axis=-1).astype(np.float32) / 255.0

    # 转换为张量
    img_tensor = torch.from_numpy(img_normalized).float().to(DEVICE)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

    mask_tensor = torch.from_numpy(mask).float().to(DEVICE)
    mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)

    control_tensor = torch.from_numpy(control).float().to(DEVICE)
    control_tensor = control_tensor.permute(2, 0, 1).unsqueeze(0)

    # 编码到潜在空间
    with torch.no_grad():
        encoder_posterior = model.encode_first_stage(img_tensor)
        x0_latent = model.get_first_stage_encoding(encoder_posterior)

        mask_latent = torch.nn.functional.interpolate(
            mask_tensor,
            size=(IMAGE_SIZE // 8, IMAGE_SIZE // 8),
            mode='nearest'
        )
        mask_latent = mask_latent.repeat(1, x0_latent.shape[1], 1, 1)

    # 条件嵌入
    text_embedding = model.get_learned_conditioning([prompt])
    unconditional_embedding = model.get_learned_conditioning([""])
    model.control_scales = [1.0] * 13

    cond = {"c_concat": [control_tensor], "c_crossattn": [text_embedding]}
    un_cond = {"c_concat": [control_tensor], "c_crossattn": [unconditional_embedding]}

    # DDIM 采样
    seed_everything(seed)

    with torch.no_grad():
        samples, _ = ddim_sampler.sample(
            S=steps,
            batch_size=1,
            shape=(4, IMAGE_SIZE // 8, IMAGE_SIZE // 8),
            conditioning=cond,
            mask=mask_latent,
            x0=x0_latent,
            unconditional_conditioning=un_cond,
            unconditional_guidance_scale=cfg_scale,
            verbose=False,
        )

        x_samples = model.decode_first_stage(samples)

    # 后处理
    result = x_samples.cpu().numpy()[0]
    result = np.transpose(result, (1, 2, 0))
    result = ((result + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    return result, hed_map


def inpaint_ours_buffer(image, mask, prompt, steps, cfg_scale, seed, buffer_size,
                        model, ddim_sampler, hed_detector):
    """
    【Ours-Buffer】本文方法 - 缓冲区边缘过滤

    - 硬边界 Mask
    - 过滤缓冲区内的 HED 边缘
    - 使用标准 DDIM 采样
    """
    # 图像归一化
    img_normalized = image.astype(np.float32) / 127.5 - 1.0

    # 预处理：用简单填充替代被删区域再提取 HED
    mask_binary = (mask > 0.5).astype(np.uint8)
    inpaint_mask = (1 - mask_binary) * 255
    img_for_hed = cv2.inpaint(image, inpaint_mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)

    # 提取 HED
    hed_map = extract_hed(img_for_hed, hed_detector)

    # 计算缓冲区
    mask_gen = 1.0 - mask
    mask_gen_uint8 = (mask_gen * 255).astype(np.uint8)

    if buffer_size > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (buffer_size * 2 + 1, buffer_size * 2 + 1))
        mask_buffer_uint8 = cv2.dilate(mask_gen_uint8, kernel, iterations=1)
    else:
        mask_buffer_uint8 = mask_gen_uint8

    mask_buffer = mask_buffer_uint8.astype(np.float32) / 255.0

    # 【关键】过滤缓冲区内的 HED 边缘
    hed_filtered = hed_map.copy()
    hed_filtered[mask_buffer > 0.5] = 0

    # 转换为控制信号
    control = np.stack([hed_filtered] * 3, axis=-1).astype(np.float32) / 255.0

    # 转换为张量
    img_tensor = torch.from_numpy(img_normalized).float().to(DEVICE)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

    mask_tensor = torch.from_numpy(mask).float().to(DEVICE)
    mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)

    control_tensor = torch.from_numpy(control).float().to(DEVICE)
    control_tensor = control_tensor.permute(2, 0, 1).unsqueeze(0)

    # 编码到潜在空间
    with torch.no_grad():
        encoder_posterior = model.encode_first_stage(img_tensor)
        x0_latent = model.get_first_stage_encoding(encoder_posterior)

        mask_latent = torch.nn.functional.interpolate(
            mask_tensor,
            size=(IMAGE_SIZE // 8, IMAGE_SIZE // 8),
            mode='nearest'
        )
        mask_latent = mask_latent.repeat(1, x0_latent.shape[1], 1, 1)

    # 条件嵌入
    text_embedding = model.get_learned_conditioning([prompt])
    unconditional_embedding = model.get_learned_conditioning([""])
    model.control_scales = [1.0] * 13

    cond = {"c_concat": [control_tensor], "c_crossattn": [text_embedding]}
    un_cond = {"c_concat": [control_tensor], "c_crossattn": [unconditional_embedding]}

    # DDIM 采样
    seed_everything(seed)

    with torch.no_grad():
        samples, _ = ddim_sampler.sample(
            S=steps,
            batch_size=1,
            shape=(4, IMAGE_SIZE // 8, IMAGE_SIZE // 8),
            conditioning=cond,
            mask=mask_latent,
            x0=x0_latent,
            unconditional_conditioning=un_cond,
            unconditional_guidance_scale=cfg_scale,
            verbose=False,
        )

        x_samples = model.decode_first_stage(samples)

    # 后处理
    result = x_samples.cpu().numpy()[0]
    result = np.transpose(result, (1, 2, 0))
    result = ((result + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    return result, hed_filtered


def inpaint_ours_smooth(image, mask, prompt, steps, cfg_scale, seed,
                        buffer_size, strength_sigma,
                        model, spatial_sampler, hed_detector):
    """
    【Ours-Smooth】本文方法 - 完整版（缓冲区 + 平滑噪声）

    - 空间变化强度 Mask
    - 过滤缓冲区内的 HED 边缘
    - 使用空间变化强度采样器
    """
    # 图像归一化
    img_normalized = image.astype(np.float32) / 127.5 - 1.0

    # 预处理
    mask_binary = (mask > 0.5).astype(np.uint8)
    inpaint_mask = (1 - mask_binary) * 255
    img_for_hed = cv2.inpaint(image, inpaint_mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)

    # 提取 HED
    hed_map = extract_hed(img_for_hed, hed_detector)

    # 计算缓冲区
    mask_gen = 1.0 - mask
    mask_gen_uint8 = (mask_gen * 255).astype(np.uint8)

    if buffer_size > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (buffer_size * 2 + 1, buffer_size * 2 + 1))
        mask_buffer_uint8 = cv2.dilate(mask_gen_uint8, kernel, iterations=1)
    else:
        mask_buffer_uint8 = mask_gen_uint8

    mask_buffer = mask_buffer_uint8.astype(np.float32) / 255.0

    # 过滤 HED
    hed_filtered = hed_map.copy()
    hed_filtered[mask_buffer > 0.5] = 0

    # 转换为控制信号
    control = np.stack([hed_filtered] * 3, axis=-1).astype(np.float32) / 255.0

    # 转换为张量
    img_tensor = torch.from_numpy(img_normalized).float().to(DEVICE)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

    mask_tensor = torch.from_numpy(mask).float().to(DEVICE)
    mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)

    control_tensor = torch.from_numpy(control).float().to(DEVICE)
    control_tensor = control_tensor.permute(2, 0, 1).unsqueeze(0)

    # 编码到潜在空间
    model = spatial_sampler.model
    with torch.no_grad():
        encoder_posterior = model.encode_first_stage(img_tensor)
        x0_latent = model.get_first_stage_encoding(encoder_posterior)

        mask_latent = torch.nn.functional.interpolate(
            mask_tensor,
            size=(IMAGE_SIZE // 8, IMAGE_SIZE // 8),
            mode='nearest'
        )
        mask_latent = mask_latent.repeat(1, x0_latent.shape[1], 1, 1)

    # 条件嵌入
    text_embedding = model.get_learned_conditioning([prompt])
    unconditional_embedding = model.get_learned_conditioning([""])
    model.control_scales = [1.0] * 13

    cond = {"c_concat": [control_tensor], "c_crossattn": [text_embedding]}
    un_cond = {"c_concat": [control_tensor], "c_crossattn": [unconditional_embedding]}

    # 空间变化强度采样
    seed_everything(seed)
    strength_sigma_latent = strength_sigma / 8.0

    with torch.no_grad():
        samples, _ = spatial_sampler.sample(
            S=steps,
            batch_size=1,
            shape=(4, IMAGE_SIZE // 8, IMAGE_SIZE // 8),
            conditioning=cond,
            mask=mask_latent,
            x0=x0_latent,
            unconditional_conditioning=un_cond,
            unconditional_guidance_scale=cfg_scale,
            verbose=False,
            use_spatial_varying=True,
            strength_sigma=strength_sigma_latent,
        )

        x_samples = model.decode_first_stage(samples)

    # 后处理
    result = x_samples.cpu().numpy()[0]
    result = np.transpose(result, (1, 2, 0))
    result = ((result + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    return result, hed_filtered


def run_comparison(image, mask, prompt="high quality background",
                   steps=50, cfg_scale=9.0, seed=42,
                   buffer_size=10, strength_sigma=100.0):
    """
    运行完整的对比实验

    Returns:
        dict: 包含所有方法的结果和时间
    """
    model, ddim_sampler, spatial_sampler, hed_detector = load_models()

    # 预处理
    img_resized, mask_resized = preprocess_image(image, mask)

    results = {}

    # 1. Baseline
    print("\n[1/3] 运行 Baseline（标准 DDIM）...")
    t0 = time.time()
    result_baseline, hed_baseline = inpaint_baseline(
        img_resized, mask_resized, prompt, steps, cfg_scale, seed,
        model, ddim_sampler, hed_detector
    )
    t_baseline = time.time() - t0
    results['baseline'] = {
        'result': result_baseline,
        'hed': hed_baseline,
        'time': t_baseline,
        'name': 'Baseline (Standard DDIM)'
    }
    print(f"    完成，耗时 {t_baseline:.2f}s")

    # 2. Ours-Buffer
    print("\n[2/3] 运行 Ours-Buffer（缓冲区边缘过滤）...")
    t0 = time.time()
    result_buffer, hed_buffer = inpaint_ours_buffer(
        img_resized, mask_resized, prompt, steps, cfg_scale, seed, buffer_size,
        model, ddim_sampler, hed_detector
    )
    t_buffer = time.time() - t0
    results['ours_buffer'] = {
        'result': result_buffer,
        'hed': hed_buffer,
        'time': t_buffer,
        'name': 'Ours (Buffer Filtering)'
    }
    print(f"    完成，耗时 {t_buffer:.2f}s")

    # 3. Ours-Smooth
    print("\n[3/3] 运行 Ours-Smooth（完整方法）...")
    t0 = time.time()
    result_smooth, hed_smooth = inpaint_ours_smooth(
        img_resized, mask_resized, prompt, steps, cfg_scale, seed,
        buffer_size, strength_sigma,
        model, spatial_sampler, hed_detector
    )
    t_smooth = time.time() - t0
    results['ours_smooth'] = {
        'result': result_smooth,
        'hed': hed_smooth,
        'time': t_smooth,
        'name': 'Ours (Full Method)'
    }
    print(f"    完成，耗时 {t_smooth:.2f}s")

    # 添加原图和 mask 信息
    results['input'] = {
        'image': img_resized,
        'mask': mask_resized
    }

    return results


def create_comparison_image(results):
    """
    创建对比可视化图像

    布局:
    [原图] [Mask] [HED-Baseline] [HED-Ours]
    [Baseline结果] [Ours-Buffer结果] [Ours-Smooth结果] [空白/指标]
    """
    img = results['input']['image']
    mask = results['input']['mask']

    h, w = img.shape[:2]

    # 创建 2x4 网格
    canvas = np.ones((h * 2 + 20, w * 4 + 60, 3), dtype=np.uint8) * 255

    # 第一行
    # 原图
    canvas[0:h, 0:w] = img

    # Mask 可视化
    mask_vis = np.zeros((h, w, 3), dtype=np.uint8)
    mask_vis[:, :, 2] = 100  # 蓝色背景
    mask_vis[mask < 0.5, 0] = 255  # 生成区红色
    mask_vis[mask < 0.5, 1] = 0
    mask_vis[mask < 0.5, 2] = 0
    canvas[0:h, w+20:2*w+20] = mask_vis

    # HED-Baseline
    hed_baseline = results['baseline']['hed']
    hed_baseline_rgb = cv2.cvtColor(hed_baseline, cv2.COLOR_GRAY2RGB)
    canvas[0:h, 2*w+40:3*w+40] = hed_baseline_rgb

    # HED-Ours
    hed_ours = results['ours_buffer']['hed']
    hed_ours_rgb = cv2.cvtColor(hed_ours, cv2.COLOR_GRAY2RGB)
    canvas[0:h, 3*w+60:4*w+60] = hed_ours_rgb

    # 第二行
    y_offset = h + 20

    # Baseline 结果
    canvas[y_offset:y_offset+h, 0:w] = results['baseline']['result']

    # Ours-Buffer 结果
    canvas[y_offset:y_offset+h, w+20:2*w+20] = results['ours_buffer']['result']

    # Ours-Smooth 结果
    canvas[y_offset:y_offset+h, 2*w+40:3*w+40] = results['ours_smooth']['result']

    # 时间信息
    info_area = np.ones((h, w, 3), dtype=np.uint8) * 240
    cv2.putText(info_area, "Time Comparison:", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    cv2.putText(info_area, f"Baseline: {results['baseline']['time']:.2f}s", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(info_area, f"Ours-Buffer: {results['ours_buffer']['time']:.2f}s", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(info_area, f"Ours-Smooth: {results['ours_smooth']['time']:.2f}s", (20, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    canvas[y_offset:y_offset+h, 3*w+60:4*w+60] = info_area

    # 添加标签
    font = cv2.FONT_HERSHEY_SIMPLEX
    labels_row1 = ["Input Image", "Mask (Red=Gen)", "HED (Baseline)", "HED (Ours)"]
    labels_row2 = ["Baseline Result", "Ours-Buffer", "Ours-Smooth", "Time Info"]

    return canvas


def save_individual_results(results, output_dir):
    """保存单独的结果图像"""
    os.makedirs(output_dir, exist_ok=True)

    # 保存原图
    cv2.imwrite(os.path.join(output_dir, "input.png"),
                cv2.cvtColor(results['input']['image'], cv2.COLOR_RGB2BGR))

    # 保存 mask
    mask_vis = (results['input']['mask'] * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(output_dir, "mask.png"), mask_vis)

    # 保存各方法结果
    for key in ['baseline', 'ours_buffer', 'ours_smooth']:
        result = results[key]['result']
        hed = results[key]['hed']

        cv2.imwrite(os.path.join(output_dir, f"{key}_result.png"),
                    cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(output_dir, f"{key}_hed.png"), hed)

    # 保存对比图
    comparison = create_comparison_image(results)
    cv2.imwrite(os.path.join(output_dir, "comparison.png"),
                cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR))

    # 保存时间信息
    with open(os.path.join(output_dir, "timing.txt"), "w") as f:
        f.write("Inpainting Comparison Results\n")
        f.write("=" * 40 + "\n\n")
        for key in ['baseline', 'ours_buffer', 'ours_smooth']:
            f.write(f"{results[key]['name']}: {results[key]['time']:.3f}s\n")

    print(f"\n✅ 结果已保存到: {output_dir}")


# ==================== Gradio 界面 ====================

def create_gradio_interface():
    """创建 Gradio 对比实验界面"""
    import gradio as gr

    def run_gradio_comparison(image, mask_image, prompt, steps, cfg_scale, seed,
                              buffer_size, strength_sigma):
        if image is None:
            return None, None, None, None, "请上传图像"

        # 处理 mask
        if mask_image is None:
            # 创建默认 mask（中心区域为生成区）
            h, w = image.shape[:2]
            mask = np.ones((h, w), dtype=np.float32)
            cx, cy = w // 2, h // 2
            r = min(w, h) // 4
            cv2.circle(mask, (cx, cy), r, 0.0, -1)
        else:
            # 从 mask 图像提取
            if len(mask_image.shape) == 3:
                mask = cv2.cvtColor(mask_image, cv2.COLOR_RGB2GRAY)
            else:
                mask = mask_image
            mask = (mask > 127).astype(np.float32)

        # 运行对比
        results = run_comparison(
            image, mask, prompt,
            int(steps), cfg_scale, int(seed),
            int(buffer_size), strength_sigma
        )

        # 创建对比图
        comparison = create_comparison_image(results)

        info = f"""
对比实验完成！

⏱️ 耗时统计:
- Baseline: {results['baseline']['time']:.2f}s
- Ours-Buffer: {results['ours_buffer']['time']:.2f}s  
- Ours-Smooth: {results['ours_smooth']['time']:.2f}s

📊 方法说明:
- Baseline: 标准 DDIM，无边缘过滤，硬边界
- Ours-Buffer: 启用缓冲区边缘过滤，硬边界
- Ours-Smooth: 完整方法（边缘过滤 + 平滑噪声）
"""

        return (results['baseline']['result'],
                results['ours_buffer']['result'],
                results['ours_smooth']['result'],
                comparison,
                info)

    with gr.Blocks(title="Inpainting 对比实验") as demo:
        gr.Markdown("# 🔬 Inpainting 方法对比实验")
        gr.Markdown("比较 Baseline vs Ours-Buffer vs Ours-Smooth 三种方法的效果")

        with gr.Row():
            with gr.Column(scale=1):
                input_image = gr.Image(label="输入图像", type="numpy")
                mask_image = gr.Image(label="Mask (白=保留, 黑=生成)", type="numpy")

                prompt = gr.Textbox(label="Prompt", value="high quality detailed background")

                with gr.Row():
                    steps = gr.Slider(10, 100, value=50, step=5, label="Steps")
                    cfg_scale = gr.Slider(1.0, 15.0, value=9.0, step=0.5, label="CFG Scale")

                with gr.Row():
                    seed = gr.Number(label="Seed", value=42)
                    buffer_size = gr.Slider(0, 30, value=10, step=1, label="Buffer Size")

                strength_sigma = gr.Slider(20, 200, value=100, step=10,
                                           label="Strength Sigma (平滑过渡宽度)")

                run_btn = gr.Button("🚀 运行对比实验", variant="primary")

            with gr.Column(scale=2):
                with gr.Row():
                    result_baseline = gr.Image(label="Baseline 结果")
                    result_buffer = gr.Image(label="Ours-Buffer 结果")
                    result_smooth = gr.Image(label="Ours-Smooth 结果")

                comparison_image = gr.Image(label="完整对比图")
                info_text = gr.Textbox(label="实验信息", lines=10)

        run_btn.click(
            fn=run_gradio_comparison,
            inputs=[input_image, mask_image, prompt, steps, cfg_scale, seed,
                    buffer_size, strength_sigma],
            outputs=[result_baseline, result_buffer, result_smooth,
                     comparison_image, info_text]
        )

    return demo


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(description="Inpainting 对比实验")

    parser.add_argument("--image", type=str, help="输入图像路径")
    parser.add_argument("--mask", type=str, help="Mask 图像路径 (白=保留, 黑=生成)")
    parser.add_argument("--output", type=str, default="./comparison_results",
                        help="输出目录")

    parser.add_argument("--prompt", type=str, default="high quality detailed background")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg_scale", type=float, default=9.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--buffer_size", type=int, default=10)
    parser.add_argument("--strength_sigma", type=float, default=100.0)

    parser.add_argument("--gradio", action="store_true", help="启动 Gradio 界面")
    parser.add_argument("--share", action="store_true", help="生成公开链接")

    args = parser.parse_args()

    if args.gradio:
        # 启动 Gradio 界面
        demo = create_gradio_interface()
        demo.launch(share=args.share)

    elif args.image:
        # 命令行模式
        print("\n" + "=" * 60)
        print("Inpainting 对比实验")
        print("=" * 60)

        # 加载图像
        image = np.array(Image.open(args.image).convert("RGB"))

        # 加载或创建 mask
        if args.mask:
            mask_img = np.array(Image.open(args.mask).convert("L"))
            mask = (mask_img > 127).astype(np.float32)
        else:
            # 默认：中心区域为生成区
            h, w = image.shape[:2]
            mask = np.ones((h, w), dtype=np.float32)
            cx, cy = w // 2, h // 2
            r = min(w, h) // 4
            cv2.circle(mask, (cx, cy), r, 0.0, -1)
            print("⚠️ 未提供 mask，使用默认中心区域")

        # 运行对比
        results = run_comparison(
            image, mask, args.prompt,
            args.steps, args.cfg_scale, args.seed,
            args.buffer_size, args.strength_sigma
        )

        # 保存结果
        save_individual_results(results, args.output)

        print("\n" + "=" * 60)
        print("实验完成！")
        print("=" * 60)

    else:
        parser.print_help()
        print("\n示例用法:")
        print("  # 命令行运行")
        print("  python baseline_inpaint_comparison.py --image test.png --mask mask.png")
        print("")
        print("  # 启动 Gradio 界面")
        print("  python baseline_inpaint_comparison.py --gradio")


if __name__ == "__main__":
    main()
