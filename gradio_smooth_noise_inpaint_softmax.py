"""
Gradio 交互式物体擦除和图像补全界面（基于距离变换的噪声调度策略）

================================================================================
核心算法：基于距离变换的噪声调度策略
================================================================================

设图像空间为二维像素坐标系：
    p = (x, y), x ∈ [1, H], y ∈ [1, W]

设生成区域遮罩为 M，其边界点集合为 ∂M。

任意像素点 p 到遮罩边界的欧氏距离定义为：
    d(p) = min_{q=(x_q, y_q)∈∂M} √((x-x_q)² + (y-y_q)²)

该距离刻画了像素相对于生成边界的几何位置，用于衡量其应受约束或自由生成的程度。

基于距离场 d(p)，进一步构建空间噪声强度映射函数 λ(p) ∈ [0,1]，本文考虑线性与指数两种形式：

    λ(p) = {
        clip(d_p/R, 0, 1),              线性
        1 - exp(-d(p)²/(2σ²)),          指数
    }

其中 R 控制过渡区域的最大宽度，σ 控制噪声从边界向内部扩散的速率。

在前向扩散阶段，引入空间变化噪声强度，对标准扩散过程进行调制：
    x_t(p) = √ᾱ_t · x_0(p) + λ(p) · √(1-ᾱ_t) · ε(p), ε ~ N(0, I)

其中 ᾱ_t 为累计噪声调度系数。该设计使得靠近遮罩边界的像素受到较弱扰动，
而远离边界的区域逐步获得更大的生成自由度。

================================================================================
与原版差异
================================================================================

原版（withoutmask）：只在融合区做后处理混合
本版（softmax）：整个生成区都采用基于距离的噪声强度调制，在扩散过程中就实现平滑过渡

================================================================================
"""

# ==================== 导入依赖 ====================
from annotator.hed_opencv import HEDDetector
import gradio as gr
import torch
import numpy as np
import cv2
from ultralytics import YOLO
from cldm.model import create_model, load_state_dict
from cldm.ddim_hacked import DDIMSampler
from pytorch_lightning import seed_everything
from scipy import ndimage
from tqdm import tqdm
import time


# ==================== 全局配置 ====================
MODEL_CONFIG = './models/cldm_v15.yaml'
MODEL_WEIGHT = './models/control_sd15_hed.pth'
YOLO_MODEL = 'yolo11n-seg.pt'
IMAGE_SIZE = 512
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ==================== 基于距离变换的噪声调度采样器 ====================

class DistanceBasedNoiseSampler:
    """
    基于距离变换的噪声调度采样器

    核心公式：
    x_t(p) = √ᾱ_t · x_0(p) + λ(p) · √(1-ᾱ_t) · ε(p)

    其中 λ(p) 是基于距离场的噪声强度映射：
    - 线性: λ = clip(d/R, 0, 1)
    - 指数: λ = 1 - exp(-d²/(2σ²))

    整个生成区都使用这个策略，边界处噪声弱，内部噪声强。
    """

    def __init__(self, ddim_sampler):
        self.sampler = ddim_sampler
        self.model = ddim_sampler.model

    def _compute_distance_field(self, binary_mask):
        """
        计算生成区内每个像素到边界的距离场

        Args:
            binary_mask: (H, W) numpy array, 1=保留区, 0=生成区

        Returns:
            distance_field: (H, W) numpy array, 每个像素到生成区边界的距离
        """
        # 生成区: mask=0
        gen_region = (binary_mask < 0.5).astype(np.uint8)

        # 计算生成区内每个像素到边界的欧氏距离
        distance_field = ndimage.distance_transform_edt(gen_region)

        return distance_field.astype(np.float32)

    def _compute_lambda_mask(self, binary_mask, R=50.0, sigma=30.0, method='linear'):
        """
        计算噪声强度映射 λ(p)

        λ(p) = {
            clip(d/R, 0, 1),              线性
            1 - exp(-d²/(2σ²)),           指数
        }

        Args:
            binary_mask: (H, W) tensor, 1=保留区, 0=生成区
            R: 线性模式的过渡宽度
            sigma: 指数模式的扩散速率
            method: 'linear' 或 'exponential'

        Returns:
            lambda_mask: tensor, 与输入相同形状，0=边界(弱噪声), 1=内部(强噪声)
        """
        is_tensor = isinstance(binary_mask, torch.Tensor)
        device = binary_mask.device if is_tensor else None

        if is_tensor:
            if binary_mask.dim() == 4:
                mask_np = binary_mask[0, 0].cpu().numpy()
            else:
                mask_np = binary_mask.cpu().numpy()
        else:
            mask_np = binary_mask

        # 计算距离场
        distance_field = self._compute_distance_field(mask_np)

        # 计算 λ(p)
        if method == 'linear':
            # λ = clip(d/R, 0, 1)
            lambda_map = np.clip(distance_field / R, 0, 1)
        elif method == 'exponential':
            # λ = 1 - exp(-d²/(2σ²))
            lambda_map = 1.0 - np.exp(-(distance_field ** 2) / (2 * sigma ** 2))
        else:
            raise ValueError(f"Unknown method: {method}")

        # 保留区的 λ = 0（不加噪）
        lambda_map[mask_np > 0.5] = 0.0

        lambda_map = lambda_map.astype(np.float32)

        # 转换回 tensor
        if is_tensor:
            if binary_mask.dim() == 4:
                lambda_map = np.expand_dims(lambda_map, axis=(0, 1))
                lambda_map = np.repeat(lambda_map, binary_mask.shape[0], axis=0)
                lambda_map = np.repeat(lambda_map, binary_mask.shape[1], axis=1)
            return torch.from_numpy(lambda_map).float().to(device)
        else:
            return lambda_map

    @torch.no_grad()
    def sample(self,
               S,
               batch_size,
               shape,
               conditioning=None,
               callback=None,
               img_callback=None,
               quantize_x0=False,
               eta=0.,
               mask=None,
               x0=None,
               temperature=1.,
               noise_dropout=0.,
               score_corrector=None,
               corrector_kwargs=None,
               verbose=True,
               x_T=None,
               log_every_t=100,
               unconditional_guidance_scale=1.,
               unconditional_conditioning=None,
               dynamic_threshold=None,
               ucg_schedule=None,
               # 基于距离的噪声调度参数
               use_distance_noise=True,
               noise_method='linear',  # 'linear' 或 'exponential'
               R=50.0,                  # 线性模式过渡宽度
               sigma=30.0,              # 指数模式扩散速率
               **kwargs):
        """
        基于距离变换的噪声调度采样

        核心公式：
        x_t(p) = √ᾱ_t · x_0(p) + λ(p) · √(1-ᾱ_t) · ε(p)

        Args:
            use_distance_noise: 是否启用基于距离的噪声调度
            noise_method: 噪声强度映射方法 ('linear' 或 'exponential')
            R: 线性模式的过渡宽度参数（像素）
            sigma: 指数模式的扩散速率参数（像素）
        """
        self.sampler.make_schedule(ddim_num_steps=S, ddim_eta=eta, verbose=verbose)

        device = self.model.betas.device
        C, H, W = shape
        size = (batch_size, C, H, W)

        print(f'Data shape: {size}, eta {eta}')
        print(f'基于距离的噪声调度: enabled={use_distance_noise}, method={noise_method}')
        if noise_method == 'linear':
            print(f'  线性模式: R={R} (过渡宽度)')
        else:
            print(f'  指数模式: σ={sigma} (扩散速率)')

        # 初始化噪声
        if x_T is None:
            img = torch.randn(size, device=device)
        else:
            img = x_T

        timesteps = self.sampler.ddim_timesteps

        # 计算 λ(p) mask
        lambda_mask = None
        if mask is not None and use_distance_noise:
            print(f"  计算噪声强度映射 λ(p)...")
            lambda_mask = self._compute_lambda_mask(
                mask, R=R, sigma=sigma, method=noise_method
            )
            print(f"  λ(p) 范围: [{lambda_mask.min().item():.3f}, {lambda_mask.max().item():.3f}]")
            print(f"  - λ=0: 边界处（弱噪声）, λ=1: 内部（强噪声）")

        intermediates = {'x_inter': [img], 'pred_x0': [img]}
        time_range = np.flip(timesteps)
        total_steps = timesteps.shape[0]

        print(f"Running Distance-Based Noise Scheduling with {total_steps} timesteps")

        iterator = tqdm(time_range, desc='Distance-Based Noise Sampler', total=total_steps)

        for i, step in enumerate(iterator):
            index = total_steps - i - 1
            ts = torch.full((batch_size,), step, device=device, dtype=torch.long)

            # ============================================================
            # 核心：基于距离的噪声调制
            # ============================================================
            # 公式: x_t(p) = √ᾱ_t · x_0(p) + λ(p) · √(1-ᾱ_t) · ε(p)
            #
            # 等价于: x_t = x0_at_t + λ(p) · (x_t_full - x0_at_t)
            # 其中 x0_at_t = √ᾱ_t · x_0, x_t_full = √ᾱ_t · x_0 + √(1-ᾱ_t) · ε
            # ============================================================

            if mask is not None and x0 is not None:
                # 原图在当前时间步 t 的标准加噪版本
                x0_noised_t = self.model.q_sample(x0, ts)

                if lambda_mask is not None:
                    # 获取 √ᾱ_t 和 √(1-ᾱ_t)
                    sqrt_alphas_cumprod = self.model.sqrt_alphas_cumprod[ts].view(-1, 1, 1, 1)

                    # x0 在 t 时刻的确定性分量（无噪声部分）
                    x0_at_t = sqrt_alphas_cumprod * x0

                    # 噪声调制：x_t = x0_at_t + λ(p) · (x0_noised_t - x0_at_t)
                    # λ=0 (边界): x_t = x0_at_t (弱噪声，接近原图结构)
                    # λ=1 (内部): x_t = x0_noised_t (正常噪声，完全生成)
                    x0_modulated = x0_at_t + lambda_mask * (x0_noised_t - x0_at_t)

                    # 混合：保留区用原图加噪，生成区用调制版本
                    # mask: 1=保留区, 0=生成区
                    # 保留区: 完全用原图加噪
                    # 生成区: 用 λ 调制的版本
                    img = mask * x0_noised_t + (1. - mask) * (
                        (1. - lambda_mask) * x0_modulated + lambda_mask * img
                    )
                else:
                    # 硬边界（无调制）
                    img = mask * x0_noised_t + (1. - mask) * img

            if ucg_schedule is not None:
                unconditional_guidance_scale = ucg_schedule[i]

            # 标准 DDIM 去噪步骤
            outs = self.sampler.p_sample_ddim(
                img, conditioning, ts, index=index,
                use_original_steps=False,
                quantize_denoised=quantize_x0,
                temperature=temperature,
                noise_dropout=noise_dropout,
                score_corrector=score_corrector,
                corrector_kwargs=corrector_kwargs,
                unconditional_guidance_scale=unconditional_guidance_scale,
                unconditional_conditioning=unconditional_conditioning,
                dynamic_threshold=dynamic_threshold
            )
            img_denoised, pred_x0 = outs

            # 去噪后的混合（同一时间步 t-1）
            if lambda_mask is not None and x0 is not None:
                if i < total_steps - 1:
                    # 计算 x0 在 t-1 的调制版本
                    ts_prev = torch.full((batch_size,), time_range[i + 1], device=device, dtype=torch.long)
                    x0_noised_prev = self.model.q_sample(x0, ts_prev)
                    sqrt_alphas_cumprod_prev = self.model.sqrt_alphas_cumprod[ts_prev].view(-1, 1, 1, 1)
                    x0_at_prev = sqrt_alphas_cumprod_prev * x0
                    x0_modulated_prev = x0_at_prev + lambda_mask * (x0_noised_prev - x0_at_prev)
                else:
                    # 最后一步，直接用 x0
                    x0_modulated_prev = x0

                # 混合去噪结果
                # 保留区: 用原图的 t-1 版本
                # 生成区: 用 λ 调制的混合
                img = mask * x0_noised_prev if i < total_steps - 1 else mask * x0
                img = img + (1. - mask) * (
                    (1. - lambda_mask) * x0_modulated_prev + lambda_mask * img_denoised
                )
            else:
                img = img_denoised

            if callback:
                callback(i)
            if img_callback:
                img_callback(pred_x0, i)

            if index % log_every_t == 0 or index == total_steps - 1:
                intermediates['x_inter'].append(img)
                intermediates['pred_x0'].append(pred_x0)

        return img, intermediates


# ==================== 模型加载 ====================
print("正在加载模型...")

print("  加载 ControlNet HED 模型...")
controlnet_model = create_model(MODEL_CONFIG).cpu()
controlnet_model.load_state_dict(load_state_dict(MODEL_WEIGHT, location=DEVICE))
controlnet_model = controlnet_model.to(DEVICE)

ddim_sampler = DDIMSampler(controlnet_model)
distance_noise_sampler = DistanceBasedNoiseSampler(ddim_sampler)
print("  ✅ ControlNet 加载完成")

print("  加载 YOLO 分割模型...")
yolo_model = YOLO(YOLO_MODEL)
print("  ✅ YOLO 加载完成")

print("  加载 HED 检测器...")
hed_detector = HEDDetector()
print("  ✅ HED 加载完成")

print("✅ 所有模型加载完成！\n")


# ==================== 工具函数 ====================

def extract_hed(img_uint8):
    """提取图像的 HED 软边缘"""
    return hed_detector(img_uint8)


def resize_image_keep_aspect(img, target_size=512):
    """保持宽高比缩放图像，并填充到正方形"""
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    canvas = np.ones((target_size, target_size, 3), dtype=np.uint8) * 255
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = img_resized

    return canvas, (x_offset, y_offset, new_w, new_h)


def detect_all_objects(image, conf_threshold=0.25):
    """使用YOLO检测图像中的所有物体"""
    h, w = image.shape[:2]
    results = yolo_model(image, conf=conf_threshold, verbose=False)

    if len(results) == 0 or results[0].masks is None:
        return None, image, [], "未检测到任何物体，请降低置信度阈值"

    masks = results[0].masks.data.cpu().numpy()
    boxes = results[0].boxes.xyxy.cpu().numpy()
    classes = results[0].boxes.cls.cpu().numpy()
    confs = results[0].boxes.conf.cpu().numpy()

    masks_resized = []
    for mask in masks:
        mask_resized = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        mask_resized = (mask_resized > 0.5).astype(np.float32)
        masks_resized.append(mask_resized)

    detection_results = {
        'masks': masks_resized,
        'boxes': boxes,
        'classes': classes,
        'confs': confs
    }

    annotated_img = image.copy()
    object_choices = []

    for i, (box, cls, conf) in enumerate(zip(boxes, classes, confs)):
        class_name = yolo_model.names[int(cls)]
        x1, y1, x2, y2 = box.astype(int)
        color = (0, 255, 0)
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
        label = f"{i+1}. {class_name} {conf:.2f}"
        cv2.putText(annotated_img, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        object_choices.append(f"{i+1}. {class_name} (置信度: {conf:.2f})")

    info = f"✅ 检测到 {len(object_choices)} 个物体！请点击绿框内的物体"
    return detection_results, annotated_img, object_choices, info


def inpaint_with_distance_noise(image, mask, prompt="high quality, detailed",
                                steps=50, cfg_scale=9.0, seed=42,
                                buffer_size=10, hed_feather=0,
                                use_distance_noise=True,
                                noise_method='linear',
                                R=50.0, sigma=30.0,
                                custom_hed=None,
                                original_mask=None,
                                heatmap_gamma=1.0):
    """
    使用基于距离的噪声调度进行图像补全

    核心公式：
    x_t(p) = √ᾱ_t · x_0(p) + λ(p) · √(1-ᾱ_t) · ε(p)

    λ(p) = {
        clip(d/R, 0, 1),              线性
        1 - exp(-d²/(2σ²)),           指数
    }

    Args:
        mask: 用于生成区的 mask（可能已外扩）
        original_mask: 用于 HED 处理的原始 mask（未外扩），如果为 None 则使用 mask
    """
    # 如果没有提供原始 mask，使用传入的 mask
    if original_mask is None:
        original_mask = mask

    # 1. 转换图像到 [-1, 1]
    img_normalized = image.astype(np.float32) / 127.5 - 1.0

    # 2. 预处理修复区域（使用原始 mask，不受生成区外扩影响）
    img_uint8 = image.copy()
    # 使用原始 mask 进行预处理，这样 HED 提取不受生成区外扩影响
    original_mask_binary = (original_mask > 0.5).astype(np.uint8)

    if original_mask_binary.sum() < original_mask_binary.size:
        inpaint_mask = (1 - original_mask_binary) * 255
        img_for_detection = cv2.inpaint(img_uint8, inpaint_mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    else:
        img_for_detection = img_uint8

    # 3. 提取或使用自定义HED
    if custom_hed is not None:
        print("  📤 使用自定义 HED 图")
        if len(custom_hed.shape) == 3:
            hed_map = cv2.cvtColor(custom_hed, cv2.COLOR_RGB2GRAY)
        else:
            hed_map = custom_hed.copy()
        if hed_map.shape[:2] != image.shape[:2]:
            hed_map = cv2.resize(hed_map, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        hed_map = hed_map.astype(np.uint8)
    else:
        print("  🔍 自动提取 HED 图")
        hed_map = extract_hed(img_for_detection)

    # 4. 定义区域
    # 生成区：使用外扩后的 mask（用于实际生成）
    mask_gen = (1.0 - mask)
    mask_gen_uint8 = (mask_gen * 255).astype(np.uint8)

    # HED遮挡区：使用原始 mask（不受生成区外扩影响）
    mask_hed_gen = (1.0 - original_mask)
    mask_hed_gen_uint8 = (mask_hed_gen * 255).astype(np.uint8)

    # 构造缓冲区（基于原始mask，用于HED遮挡外扩）
    if buffer_size > 0:
        kernel_buffer = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (buffer_size * 2 + 1, buffer_size * 2 + 1)
        )
        # HED遮挡缓冲区基于原始mask外扩
        mask_buffer_uint8 = cv2.dilate(mask_hed_gen_uint8, kernel_buffer, iterations=1)
    else:
        mask_buffer_uint8 = mask_hed_gen_uint8

    mask_buffer = mask_buffer_uint8.astype(np.float32) / 255.0

    print(f"  📐 区域统计: 生成区={mask_gen.sum():.0f}px (外扩后), HED遮挡={mask_hed_gen.sum():.0f}px (原始), 缓冲区HED删除={mask_buffer.sum():.0f}px")

    # 过滤HED边缘
    if hed_feather > 0:
        feather_kernel = int(hed_feather)
        if feather_kernel % 2 == 0:
            feather_kernel += 1
        feather_kernel = max(3, feather_kernel)

        mask_buffer_feathered = cv2.GaussianBlur(
            (mask_buffer * 255).astype(np.uint8),
            (feather_kernel, feather_kernel), 0
        ).astype(np.float32) / 255.0

        hed_keep_weight = 1.0 - mask_buffer_feathered
        hed_filtered = (hed_map.astype(np.float32) * hed_keep_weight).astype(np.uint8)
    else:
        hed_filtered = hed_map.copy()
        hed_filtered[mask_buffer > 0.5] = 0

    control = np.stack([hed_filtered] * 3, axis=-1).astype(np.float32) / 255.0

    # 5. 转换为张量
    img_tensor = torch.from_numpy(img_normalized).float().to(DEVICE)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

    mask_tensor = torch.from_numpy(mask).float().to(DEVICE)
    mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)

    control_tensor = torch.from_numpy(control).float().to(DEVICE)
    control_tensor = control_tensor.permute(2, 0, 1).unsqueeze(0)

    # 6. 编码到潜在空间
    with torch.no_grad():
        encoder_posterior = controlnet_model.encode_first_stage(img_tensor)
        x0_latent = controlnet_model.get_first_stage_encoding(encoder_posterior)

        mask_latent = torch.nn.functional.interpolate(
            mask_tensor,
            size=(IMAGE_SIZE // 8, IMAGE_SIZE // 8),
            mode='nearest'
        )
        mask_latent = mask_latent.repeat(1, x0_latent.shape[1], 1, 1)

    # 7. 准备条件
    text_embedding = controlnet_model.get_learned_conditioning([prompt])
    unconditional_embedding = controlnet_model.get_learned_conditioning([""])

    controlnet_model.control_scales = [1.0] * 13

    cond = {"c_concat": [control_tensor], "c_crossattn": [text_embedding]}
    un_cond = {"c_concat": [control_tensor], "c_crossattn": [unconditional_embedding]}

    # 8. DDIM采样（使用基于距离的噪声调度）
    seed_everything(seed)

    # 将图像空间参数转换为潜在空间
    R_latent = R / 8.0
    sigma_latent = sigma / 8.0

    print(f"  📐 噪声调度模式: {noise_method}")
    if noise_method == 'linear':
        print(f"    线性: λ = clip(d/{R}, 0, 1), 潜在空间 R={R_latent:.1f}")
    else:
        print(f"    指数: λ = 1 - exp(-d²/(2×{sigma}²)), 潜在空间 σ={sigma_latent:.1f}")

    with torch.no_grad():
        samples, _ = distance_noise_sampler.sample(
            S=steps,
            batch_size=1,
            shape=(4, IMAGE_SIZE // 8, IMAGE_SIZE // 8),
            conditioning=cond,
            mask=mask_latent,
            x0=x0_latent,
            unconditional_conditioning=un_cond,
            unconditional_guidance_scale=cfg_scale,
            verbose=False,
            use_distance_noise=use_distance_noise,
            noise_method=noise_method,
            R=R_latent,
            sigma=sigma_latent,
        )

        x_samples = controlnet_model.decode_first_stage(samples)

    # 9. 转换回图像
    result = x_samples.cpu().numpy()[0]
    result = np.transpose(result, (1, 2, 0))
    result = ((result + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    # 10. 生成可视化
    # λ(p) 热力图 - 使用图像空间参数（而非潜在空间）以便更直观
    # 在图像空间重新计算距离场和 lambda
    gen_mask_img = (1.0 - mask)  # 1=生成区，0=保留区
    gen_region_img = (gen_mask_img > 0.5).astype(np.uint8)
    distance_field_img = ndimage.distance_transform_edt(gen_region_img)

    # 使用图像空间的 R 和 sigma（用户输入的原始值）
    if noise_method == 'linear':
        lambda_map_img = np.clip(distance_field_img / R, 0, 1)
        print(f"  🎨 热力图: 线性模式, R={R}, 距离范围=[0, {distance_field_img.max():.1f}]")
    else:
        lambda_map_img = 1.0 - np.exp(-(distance_field_img ** 2) / (2 * sigma ** 2))
        print(f"  🎨 热力图: 指数模式, σ={sigma}, 距离范围=[0, {distance_field_img.max():.1f}]")

    lambda_map_img[gen_mask_img < 0.5] = 0.0  # 保留区 λ=0

    print(f"  📊 λ(p) 范围: [{lambda_map_img.min():.3f}, {lambda_map_img.max():.3f}]")

    # 热力图：显示 λ 值（噪声强度），固定范围 0-1
    # 线性模式：λ = d/R，相同距离相同颜色
    # 指数模式：λ = 1 - exp(-d²/2σ²)，加权距离，不同分布
    # 这样方便对比不同方法的噪声分布差异

    # 应用 gamma 校正让颜色变化更精细
    # gamma=0.5 时：原本 λ=0-0.1 一个颜色 → 现在约 λ=0-0.02 一个颜色
    if heatmap_gamma != 1.0:
        lambda_vis = np.power(lambda_map_img, heatmap_gamma)
    else:
        lambda_vis = lambda_map_img.copy()

    print(f"  🎨 热力图: λ值 [0, 1], 方法={noise_method}, gamma={heatmap_gamma}")

    lambda_uint8 = (lambda_vis * 255).astype(np.uint8)
    lambda_heatmap = cv2.applyColorMap(lambda_uint8, cv2.COLORMAP_JET)
    lambda_heatmap = cv2.cvtColor(lambda_heatmap, cv2.COLOR_BGR2RGB)

    # Mask 可视化
    # 注意：mask_gen 是外扩后的生成区，mask_hed_gen 是原始生成区，mask_buffer 是 HED 遮挡区
    mask_vis = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    mask_vis[:, :, 2] = 100  # 蓝色背景（保留区）

    # 黄色：HED 遮挡缓冲区（原始 mask 外扩的部分，仅用于 HED 遮挡）
    hed_buffer_only = (mask_buffer > 0.5) & (mask_hed_gen < 0.5)
    mask_vis[hed_buffer_only, 0] = 255
    mask_vis[hed_buffer_only, 1] = 255
    mask_vis[hed_buffer_only, 2] = 0

    # 橙色：生成区外扩部分（外扩后比原始大的部分）
    expand_only = (mask_gen > 0.5) & (mask_hed_gen < 0.5)
    mask_vis[expand_only, 0] = 255
    mask_vis[expand_only, 1] = 128
    mask_vis[expand_only, 2] = 0

    # 红色：原始生成区（物体区域）
    mask_vis[mask_hed_gen > 0.5, 0] = 255
    mask_vis[mask_hed_gen > 0.5, 1] = 0
    mask_vis[mask_hed_gen > 0.5, 2] = 0

    # HED 图转换为 RGB（确保显示为纯黑白边缘图，不受噪声调度影响）
    hed_rgb = np.stack([hed_filtered, hed_filtered, hed_filtered], axis=-1)

    return result, hed_rgb, mask_vis, lambda_heatmap


# ==================== Gradio 界面逻辑 ====================

class AppState:
    def __init__(self):
        self.original_image = None
        self.resized_image = None
        self.current_mask = None
        self.transform_info = None
        self.detection_results = None
        self.annotated_image = None


app_state = AppState()


def process_upload(image):
    if image is None:
        return None, None, "请先上传图像"

    resized, transform_info = resize_image_keep_aspect(image, IMAGE_SIZE)

    app_state.original_image = image
    app_state.resized_image = resized
    app_state.transform_info = transform_info
    app_state.current_mask = None
    app_state.detection_results = None
    app_state.annotated_image = None

    return resized, None, "✅ 图像已上传！请设置置信度阈值并点击'检测物体'按钮"


def process_detect(conf_threshold):
    if app_state.resized_image is None:
        return app_state.resized_image, None, "请先上传图像"

    detection_results, annotated_img, object_choices, info = detect_all_objects(
        app_state.resized_image, conf_threshold
    )

    if detection_results is None:
        return app_state.resized_image, None, info

    app_state.detection_results = detection_results
    app_state.annotated_image = annotated_img
    app_state.current_mask = None

    return annotated_img, None, info


def process_click(evt: gr.SelectData):
    if app_state.resized_image is None:
        return app_state.resized_image, None, "请先上传图像"

    if app_state.detection_results is None:
        return app_state.resized_image, None, "请先点击'检测物体'按钮"

    x, y = int(evt.index[0]), int(evt.index[1])

    masks = app_state.detection_results['masks']
    classes = app_state.detection_results['classes']
    confs = app_state.detection_results['confs']

    mask_areas = [(i, np.sum(mask > 0.5)) for i, mask in enumerate(masks)]
    mask_areas_sorted = sorted(mask_areas, key=lambda x: x[1])

    clicked_mask = None
    clicked_idx = -1

    for i, area in mask_areas_sorted:
        mask = masks[i]
        if mask[y, x] > 0.5:
            clicked_mask = mask
            clicked_idx = i
            break

    if clicked_mask is None:
        return app_state.annotated_image, None, f"点击位置 ({x}, {y}) 没有检测到物体"

    binary_mask = (clicked_mask > 0.5).astype(np.uint8)
    app_state.current_mask = binary_mask

    vis_img = app_state.resized_image.copy()
    red_overlay = np.zeros_like(vis_img)
    red_overlay[:, :] = (255, 0, 0)
    vis_img[binary_mask == 1] = (
        vis_img[binary_mask == 1] * 0.5 + red_overlay[binary_mask == 1] * 0.5
    ).astype(np.uint8)

    class_name = yolo_model.names[int(classes[clicked_idx])]
    confidence = confs[clicked_idx]

    info = f"✅ 已选择: {class_name} (置信度: {confidence:.2f})\n\n点击'开始生成'按钮进行图像补全"

    return vis_img, None, info


def process_inpaint(prompt, steps, cfg_scale, seed, gen_expand, buffer_size, hed_feather,
                    use_distance_noise, noise_method, R, sigma, heatmap_gamma,
                    use_custom_hed, custom_hed_image):
    if app_state.resized_image is None:
        return None, None, None, None, None, None, "请先上传图像"

    if app_state.current_mask is None:
        return None, None, None, None, None, None, "请先点击物体以生成mask"

    # 反转mask（YOLO: 1=物体，ControlNet: 1=保留，0=修复）
    original_mask_gen = app_state.current_mask.astype(np.float32)  # 1=物体（生成区）
    original_mask_for_hed = 1 - original_mask_gen  # 原始mask，用于HED遮挡（不外扩）
    mask_for_inpaint = original_mask_for_hed.copy()  # 1=保留，0=修复

    # 生成区外扩（只影响生成区，不影响HED遮挡）
    gen_expand = float(gen_expand)
    if gen_expand > 0:
        kernel_size = int(gen_expand * 2 + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel_size = max(3, kernel_size)

        mask_gen_uint8 = (original_mask_gen * 255).astype(np.uint8)
        kernel_expand = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask_gen_expanded = cv2.dilate(mask_gen_uint8, kernel_expand, iterations=1)
        mask_expanded_binary = mask_gen_expanded.astype(np.float32) / 255.0

        # 调试信息
        orig_area = np.sum(original_mask_gen > 0.5)
        expanded_area = np.sum(mask_expanded_binary > 0.5)
        print(f"  📐 生成区外扩: 原始面积={orig_area}, 外扩后={expanded_area}, 增加={expanded_area - orig_area}像素")

        mask_for_inpaint = 1 - mask_expanded_binary  # 外扩后的mask用于生成
        print(f"  🔄 生成区外扩: {gen_expand}px（HED遮挡保持原始大小）")

    # 处理自定义 HED
    custom_hed = None
    if use_custom_hed and custom_hed_image is not None:
        custom_hed = custom_hed_image

    start_time = time.time()
    result, control_map, mask_vis, lambda_heatmap = inpaint_with_distance_noise(
        app_state.resized_image,
        mask_for_inpaint,  # 外扩后的mask用于生成区
        prompt=prompt,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        buffer_size=buffer_size,
        hed_feather=hed_feather,
        use_distance_noise=use_distance_noise,
        noise_method=noise_method,
        R=R,
        sigma=sigma,
        custom_hed=custom_hed,
        original_mask=original_mask_for_hed,  # 原始mask用于HED遮挡
        heatmap_gamma=heatmap_gamma,
    )
    elapsed = time.time() - start_time

    # 生成 256x256 配对图像
    TARGET_256 = 256
    img_256 = cv2.resize(app_state.resized_image, (TARGET_256, TARGET_256), interpolation=cv2.INTER_LANCZOS4)
    gen_mask = 1 - mask_for_inpaint
    gen_mask_uint8 = (gen_mask * 255).astype(np.uint8)
    gen_mask_256 = cv2.resize(gen_mask_uint8, (TARGET_256, TARGET_256), interpolation=cv2.INTER_NEAREST)
    gen_mask_256 = (gen_mask_256 > 127).astype(np.uint8) * 255
    mask_256 = 255 - gen_mask_256
    mask_256_rgb = np.stack([mask_256] * 3, axis=-1)

    method_text = "线性 (λ=d/R)" if noise_method == 'linear' else "指数 (λ=1-e^(-d²/2σ²))"
    param_text = f"R={R}" if noise_method == 'linear' else f"σ={sigma}"
    expand_text = f"\n外扩: {gen_expand}px" if gen_expand > 0 else ""

    info = f"✅ 生成完成！\n耗时: {elapsed:.2f} 秒\n步数: {steps}\nCFG: {cfg_scale}\n种子: {seed}{expand_text}\n\n📐 噪声调度:\n方法: {method_text}\n参数: {param_text}"

    return result, control_map, mask_vis, lambda_heatmap, img_256, mask_256_rgb, info


def reset_state():
    app_state.original_image = None
    app_state.resized_image = None
    app_state.current_mask = None
    app_state.transform_info = None
    app_state.detection_results = None
    app_state.annotated_image = None

    return None, None, None, None, None, None, None, None, "已重置，请上传新图像"


# ==================== 创建 Gradio 界面 ====================

with gr.Blocks(title="ControlNet 基于距离的噪声调度") as demo:
    gr.Markdown("""
    # 🎨 ControlNet 物体擦除（基于距离变换的噪声调度策略）
    
    ## 核心算法
    
    **前向扩散公式：**
    
    `x_t(p) = √ᾱ_t · x_0(p) + λ(p) · √(1-ᾱ_t) · ε(p)`
    
    **噪声强度映射 λ(p)：**
    - 线性: `λ = clip(d/R, 0, 1)`
    - 指数: `λ = 1 - exp(-d²/(2σ²))`
    
    其中 `d(p)` 是像素到生成区边界的欧氏距离。
    
    **效果：** 边界处噪声弱（λ≈0），内部噪声强（λ≈1），实现平滑过渡。
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1️⃣ 上传图像")
            input_image = gr.Image(
                label="上传图像",
                type="numpy",
                sources=["upload"],
                interactive=True
            )

            gr.Markdown("### 2️⃣ 检测物体")
            conf_threshold = gr.Slider(
                label="检测置信度阈值",
                minimum=0.1,
                maximum=0.9,
                value=0.25,
                step=0.05
            )
            detect_btn = gr.Button("🔍 检测物体", variant="primary", size="lg")

            gr.Markdown("### 3️⃣ 点击要擦除的物体")
            click_image = gr.Image(
                label="点击绿框内的物体",
                type="numpy",
                interactive=True
            )

            gr.Markdown("### 4️⃣ 生成参数")
            prompt = gr.Textbox(
                label="文本提示",
                value="high quality, detailed, natural"
            )

            with gr.Row():
                steps = gr.Slider(label="采样步数", minimum=5, maximum=500, value=50, step=1)
                cfg_scale = gr.Slider(label="CFG Scale", minimum=1.0, maximum=50.0, value=9.0, step=0.5)

            with gr.Row():
                buffer_size = gr.Slider(label="缓冲区大小", minimum=0, maximum=80, value=10, step=2)
                hed_feather = gr.Slider(label="HED 羽化", minimum=0, maximum=101, value=0, step=2)

            gen_expand = gr.Slider(
                label="生成区外扩（像素）",
                minimum=0,
                maximum=100,
                value=0,
                step=2,
                info="外扩物体边界，让生成区域更大，0=不外扩"
            )

            gr.Markdown("### 5️⃣ 噪声调度策略（核心）")
            use_distance_noise = gr.Checkbox(
                label="启用基于距离的噪声调度",
                value=True,
                info="整个生成区都使用 λ(p) 调制噪声强度"
            )

            noise_method = gr.Radio(
                label="噪声强度映射方法",
                choices=["linear", "exponential"],
                value="linear",
                info="线性: λ=d/R | 指数: λ=1-exp(-d²/2σ²)"
            )

            with gr.Row():
                R = gr.Slider(
                    label="R (线性模式过渡宽度)",
                    minimum=10,
                    maximum=200,
                    value=50,
                    step=5,
                    info="像素单位，越大过渡越平缓"
                )
                sigma = gr.Slider(
                    label="σ (指数模式扩散速率)",
                    minimum=5,
                    maximum=100,
                    value=30,
                    step=5,
                    info="像素单位，越大过渡越平缓"
                )

            heatmap_gamma = gr.Slider(
                label="热力图精细度 (Gamma)",
                minimum=0.2,
                maximum=2.0,
                value=0.5,
                step=0.1,
                info="<1 边缘颜色变化更精细（推荐0.5），>1 中心颜色变化更精细"
            )

            gr.Markdown("### 6️⃣ 自定义 HED（可选）")
            use_custom_hed = gr.Checkbox(label="使用自定义 HED 图", value=False)
            custom_hed_image = gr.Image(
                label="上传自定义 HED 边缘图",
                type="numpy",
                sources=["upload"],
                height=120
            )

            seed = gr.Number(label="随机种子", value=42, precision=0)

            inpaint_btn = gr.Button("🚀 开始生成", variant="primary", size="lg")
            reset_btn = gr.Button("🔄 重置", variant="secondary")

        with gr.Column(scale=1):
            gr.Markdown("### 📊 生成结果")
            output_image = gr.Image(label="生成结果", type="numpy")
            control_image = gr.Image(label="HED控制图", type="numpy")

            gr.Markdown("### 🎯 可视化")
            with gr.Row():
                mask_vis_image = gr.Image(label="区域可视化（红=原始生成区，橙=外扩部分，黄=HED缓冲，蓝=保留）", type="numpy")
                lambda_heatmap_image = gr.Image(label="λ噪声强度热力图（0-1，蓝=弱，红=强）", type="numpy")

            gr.Markdown("### 📦 256x256 配对图像（可下载）")
            with gr.Row():
                img_256_image = gr.Image(label="256x256 原图", type="numpy", show_download_button=True)
                mask_256_image = gr.Image(label="256x256 Mask", type="numpy", show_download_button=True)

            status_text = gr.Textbox(label="状态", value="请上传图像开始", lines=8)

    # 事件绑定
    input_image.upload(
        fn=process_upload,
        inputs=[input_image],
        outputs=[click_image, output_image, status_text]
    )

    detect_btn.click(
        fn=process_detect,
        inputs=[conf_threshold],
        outputs=[click_image, output_image, status_text]
    )

    click_image.select(
        fn=process_click,
        inputs=None,
        outputs=[click_image, output_image, status_text]
    )

    inpaint_btn.click(
        fn=process_inpaint,
        inputs=[prompt, steps, cfg_scale, seed, gen_expand, buffer_size, hed_feather,
                use_distance_noise, noise_method, R, sigma, heatmap_gamma,
                use_custom_hed, custom_hed_image],
        outputs=[output_image, control_image, mask_vis_image, lambda_heatmap_image,
                 img_256_image, mask_256_image, status_text]
    )

    reset_btn.click(
        fn=reset_state,
        inputs=[],
        outputs=[input_image, click_image, output_image, control_image,
                 mask_vis_image, lambda_heatmap_image, img_256_image, mask_256_image, status_text]
    )

    gr.Markdown("""
    ---
    ## 📐 算法说明
    
    ### 与原版差异
    
    | 特性 | 原版 (withoutmask) | 本版 (softmax) |
    |------|-------------------|----------------|
    | 噪声策略 | 硬边界 + 后处理融合 | 整个生成区使用 λ(p) 调制 |
    | 边界处理 | 生成后 alpha blending | 生成时就平滑过渡 |
    | 数学基础 | 经验性 | 基于距离变换的噪声调度 |
    
    ### 参数选择指南
    
    | 场景 | 方法 | 参数 |
    |------|------|------|
    | 快速预览 | linear | R=30-50 |
    | 高质量 | exponential | σ=20-40 |
    | 大物体 | linear | R=80-150 |
    | 精细边界 | exponential | σ=15-25 |
    
    ### λ(p) 热力图说明
    
    - 🔴 **红色**: λ≈1，噪声强，完全自由生成
    - 🔵 **蓝色**: λ≈0，噪声弱，受原图约束
    - 过渡区域展示了噪声强度的平滑变化
    """)


if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7861,  # 使用不同端口避免冲突
        share=False
    )
