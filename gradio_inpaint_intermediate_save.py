"""
Gradio 图像补全界面 - 保存中间图像版本

================================================================================
功能说明
================================================================================

本文件基于 gradio_smooth_noise_inpaint_withoutmask.py，增加了中间图像保存功能：

1. 在补全任务中，每 N 个时间步保存一次中间图像
2. 保存的图像包括：
   - 原图加噪后的潜空间解码图像 (x0_noised)
   - 去噪后的潜空间解码图像 (denoised)
   - 拼接后的最终图像 (combined)
3. 中间图像保存在后台文件夹中

界面功能和 gradio_smooth_noise_inpaint_withoutmask.py 完全一致

================================================================================
"""

# ==================== 导入依赖 ====================
from annotator.hed_opencv import HEDDetector  # HED边缘检测器（OpenCV实现）
import gradio as gr                            # Web UI框架
import torch                                   # PyTorch深度学习框架
import numpy as np                             # 数值计算
import cv2                                     # OpenCV图像处理
from ultralytics import YOLO                   # YOLOv11实例分割
from cldm.model import create_model, load_state_dict  # ControlNet模型加载
from cldm.ddim_hacked import DDIMSampler       # DDIM采样器（支持mask inpainting）
from pytorch_lightning import seed_everything  # 随机种子设置
import time                                    # 计时
import os                                      # 文件操作
from datetime import datetime                  # 时间戳
from tqdm import tqdm                          # 进度条
from scipy import ndimage                      # 距离变换


# ==================== 全局配置 ====================
MODEL_CONFIG = './models/cldm_v15.yaml'    # ControlNet模型配置文件
MODEL_WEIGHT = './models/control_sd15_hed.pth'  # ControlNet HED权重
YOLO_MODEL = 'yolo11n-seg.pt'              # YOLO分割模型
IMAGE_SIZE = 512                            # 统一图像尺寸（SD1.5原生分辨率）
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'  # 计算设备

# 中间图像保存配置
INTERMEDIATE_SAVE_DIR = './intermediate_images'  # 中间图像保存目录
SAVE_EVERY_N_STEPS = 10  # 每N个时间步保存一次


# ==================== 模型加载 ====================
print("正在加载模型...")

# --------------- ControlNet HED 模型 ---------------
print("  加载 ControlNet HED 模型...")
controlnet_model = create_model(MODEL_CONFIG).cpu()
controlnet_model.load_state_dict(load_state_dict(MODEL_WEIGHT, location=DEVICE))
controlnet_model = controlnet_model.to(DEVICE)

# DDIM采样器
ddim_sampler = DDIMSampler(controlnet_model)
print("  ✅ ControlNet 加载完成")

# --------------- YOLO 分割模型 ---------------
print("  加载 YOLO 分割模型...")
yolo_model = YOLO(YOLO_MODEL)
print("  ✅ YOLO 加载完成")

# --------------- HED 边缘检测器 ---------------
print("  加载 HED 检测器...")
hed_detector = HEDDetector()
print("  ✅ HED 加载完成")

print("✅ 所有模型加载完成！\n")


# ==================== 中间图像保存采样器 ====================

class IntermediateSavingSampler:
    """
    支持保存中间图像的采样器（支持空间变化强度）

    在每 N 个时间步，将潜空间图像解码并保存到磁盘。
    保存的图像包括：
    1. 原图加噪后 (x0_noised)
    2. 去噪后 (denoised)  
    3. mask拼接后 (combined)
    """

    def __init__(self, ddim_sampler, model, save_dir=INTERMEDIATE_SAVE_DIR, save_every=SAVE_EVERY_N_STEPS):
        """
        Args:
            ddim_sampler: DDIM采样器实例
            model: ControlNet模型（用于VAE解码）
            save_dir: 中间图像保存目录
            save_every: 每N个时间步保存一次
        """
        self.sampler = ddim_sampler
        self.model = model
        self.save_dir = save_dir
        self.save_every = save_every
        self.current_session_dir = None

    def _create_session_dir(self):
        """创建当前会话的保存目录"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = os.path.join(self.save_dir, f"session_{timestamp}")
        os.makedirs(session_dir, exist_ok=True)
        return session_dir

    def _decode_latent_to_image(self, latent):
        """
        将潜空间表示解码为图像

        Args:
            latent: torch.Tensor (1, 4, 64, 64)，潜空间表示

        Returns:
            image: numpy array (H, W, 3)，uint8类型，RGB格式
        """
        with torch.no_grad():
            # VAE解码
            decoded = self.model.decode_first_stage(latent)
            # (1, 3, 512, 512) -> (512, 512, 3)
            image = decoded.cpu().numpy()[0]
            image = np.transpose(image, (1, 2, 0))
            # [-1, 1] -> [0, 255]
            image = ((image + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        return image

    def _save_image(self, image, step, stage, session_dir, mask_latent=None):
        """
        保存图像到磁盘（支持mask处理）

        Args:
            image: numpy array (H, W, 3)，RGB格式
            step: 当前时间步
            stage: 阶段名称 ('1_x0_noised', '2_denoised', '3_combined')
            session_dir: 会话目录
            mask_latent: 潜空间mask张量 (1, C, H, W)，1=保留，0=生成
        """
        filename = f"step_{step:04d}_{stage}.png"
        filepath = os.path.join(session_dir, filename)

        # 获取图像空间的mask（从潜空间上采样）
        if mask_latent is not None:
            # mask_latent: (1, 4, 64, 64) -> (512, 512)
            mask_np = mask_latent[0, 0].cpu().numpy()  # 取第一个通道
            # 上采样到图像空间
            mask_image = cv2.resize(mask_np, (image.shape[1], image.shape[0]),
                                    interpolation=cv2.INTER_NEAREST)
            # 1=保留区，0=生成区
            gen_region = mask_image < 0.5  # 生成区为True
            preserve_region = mask_image >= 0.5  # 保留区为True
        else:
            gen_region = None
            preserve_region = None

        if stage == "1_x0_noised" and gen_region is not None:
            # 原图加噪后：生成区涂黑，只显示保留区
            processed_image = image.copy()
            processed_image[gen_region] = 0  # 生成区涂黑
            # 保存为RGB（BGR格式）
            cv2.imwrite(filepath, cv2.cvtColor(processed_image, cv2.COLOR_RGB2BGR))

        elif stage == "2_denoised" and gen_region is not None:
            # 去噪后：只显示生成区，其余部分透明（RGBA格式）
            # 创建RGBA图像
            rgba_image = np.zeros((image.shape[0], image.shape[1], 4), dtype=np.uint8)
            rgba_image[:, :, :3] = image  # RGB通道
            rgba_image[:, :, 3] = 0  # 默认全透明
            rgba_image[gen_region, 3] = 255  # 生成区不透明
            # 保存为RGBA PNG（OpenCV使用BGRA）
            bgra_image = cv2.cvtColor(rgba_image, cv2.COLOR_RGBA2BGRA)
            cv2.imwrite(filepath, bgra_image)

        else:
            # combined 或无mask：正常保存
            cv2.imwrite(filepath, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))

        return filepath

    def _create_strength_mask(self, binary_mask, sigma):
        """
        创建强度 mask（过渡区横跨边界）

        Args:
            binary_mask: 1=保留，0=生成
            sigma: 过渡宽度

        Returns:
            strength_mask: 0=保留原图，1=完全生成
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

        binary = (mask_np > 0.5).astype(np.uint8)
        gen_region = 1 - binary

        half_sigma = sigma / 2.0

        dist_inside_gen = ndimage.distance_transform_edt(gen_region)
        dist_inside_preserve = ndimage.distance_transform_edt(binary)

        strength_mask = np.zeros_like(mask_np, dtype=np.float32)

        strength_mask[dist_inside_gen > half_sigma] = 1.0

        gen_transition = (dist_inside_gen > 0) & (dist_inside_gen <= half_sigma)
        if half_sigma > 0:
            strength_mask[gen_transition] = 0.5 + 0.5 * (dist_inside_gen[gen_transition] / half_sigma)

        preserve_transition = (dist_inside_preserve > 0) & (dist_inside_preserve <= half_sigma)
        if half_sigma > 0:
            strength_mask[preserve_transition] = 0.5 * (1.0 - dist_inside_preserve[preserve_transition] / half_sigma)

        if is_tensor:
            if binary_mask.dim() == 4:
                strength_mask = np.expand_dims(strength_mask, axis=(0, 1))
                strength_mask = np.repeat(strength_mask, binary_mask.shape[0], axis=0)
                strength_mask = np.repeat(strength_mask, binary_mask.shape[1], axis=1)
            return torch.from_numpy(strength_mask).float().to(device)
        else:
            return strength_mask

    @torch.no_grad()
    def sample_with_intermediate_save(
        self,
        S,
        batch_size,
        shape,
        conditioning=None,
        mask=None,
        x0=None,
        eta=0.,
        temperature=1.,
        noise_dropout=0.,
        verbose=True,
        x_T=None,
        unconditional_guidance_scale=1.,
        unconditional_conditioning=None,
        save_intermediate=True,
        use_spatial_varying=False,
        strength_sigma=30.0,
        **kwargs
    ):
        """
        带中间图像保存的采样方法（支持空间变化强度）

        Args:
            S: 采样步数
            batch_size: 批大小
            shape: 输出形状 (C, H, W)
            conditioning: 条件信息
            mask: 掩码 (1=保留, 0=生成)
            x0: 原图潜空间表示
            save_intermediate: 是否保存中间图像
            use_spatial_varying: 是否使用空间变化强度
            strength_sigma: 过渡带宽度（潜在空间）

        Returns:
            samples: 最终采样结果
            intermediates: 中间结果字典
            saved_images_info: 保存的图像信息列表
            session_dir: 会话目录
        """
        # 初始化DDIM schedule
        self.sampler.make_schedule(ddim_num_steps=S, ddim_eta=eta, verbose=verbose)

        device = self.model.betas.device
        C, H, W = shape
        size = (batch_size, C, H, W)

        print(f'Data shape: {size}, eta {eta}')
        print(f'中间图像保存: {"启用" if save_intermediate else "禁用"}, 每 {self.save_every} 步保存一次')
        print(f'空间变化强度: {"启用" if use_spatial_varying else "禁用"}, sigma={strength_sigma}')

        # 创建会话目录
        session_dir = None
        if save_intermediate:
            session_dir = self._create_session_dir()
            self.current_session_dir = session_dir
            print(f'📂 中间图像保存目录: {session_dir}')

        # 初始化噪声
        if x_T is None:
            img = torch.randn(size, device=device)
        else:
            img = x_T

        timesteps = self.sampler.ddim_timesteps
        time_range = np.flip(timesteps)
        total_steps = timesteps.shape[0]

        print(f"Running DDIM Sampling with {total_steps} timesteps")

        # 创建空间变化强度mask
        strength_mask = None
        if mask is not None and use_spatial_varying:
            print(f"  创建 strength mask (sigma={strength_sigma})...")
            strength_mask = self._create_strength_mask(mask, sigma=strength_sigma)
            print(f"  Strength mask 范围: [{strength_mask.min().item():.3f}, {strength_mask.max().item():.3f}]")

        intermediates = {'x_inter': [img], 'pred_x0': [img]}
        saved_images_info = []

        iterator = tqdm(time_range, desc='DDIM Sampler (中间保存)', total=total_steps)

        for i, step in enumerate(iterator):
            index = total_steps - i - 1
            ts = torch.full((batch_size,), step, device=device, dtype=torch.long)

            # ============ 1. 对原图加噪并拼接 ============
            img_orig_noised = None
            if mask is not None and x0 is not None:
                # q_sample: 对原图x0加噪到时间步t
                img_orig_noised = self.model.q_sample(x0, ts)

                # 保存加噪后的原图（每N步）- 生成区涂黑
                if save_intermediate and (i % self.save_every == 0 or i == total_steps - 1):
                    x0_noised_image = self._decode_latent_to_image(img_orig_noised)
                    filepath = self._save_image(x0_noised_image, i, "1_x0_noised", session_dir, mask_latent=mask)
                    saved_images_info.append({
                        'step': i,
                        'stage': 'x0_noised',
                        'filepath': filepath,
                        'timestep': int(step)
                    })

                # 拼接：根据是否使用空间变化强度
                if use_spatial_varying and strength_mask is not None:
                    # 噪声调制
                    x0_at_t = x0 + strength_mask * (img_orig_noised - x0)
                    img = (1. - strength_mask) * x0_at_t + strength_mask * img
                else:
                    # 硬边界拼接
                    img = img_orig_noised * mask + (1. - mask) * img

            # ============ 2. 去噪一步 ============
            outs = self.sampler.p_sample_ddim(
                img, conditioning, ts, index=index,
                use_original_steps=False,
                quantize_denoised=False,
                temperature=temperature,
                noise_dropout=noise_dropout,
                unconditional_guidance_scale=unconditional_guidance_scale,
                unconditional_conditioning=unconditional_conditioning,
            )
            img_denoised, pred_x0 = outs

            # 保存去噪后的图像（每N步）- 只显示生成区，其余透明
            if save_intermediate and (i % self.save_every == 0 or i == total_steps - 1):
                denoised_image = self._decode_latent_to_image(img_denoised)
                filepath = self._save_image(denoised_image, i, "2_denoised", session_dir, mask_latent=mask)
                saved_images_info.append({
                    'step': i,
                    'stage': 'denoised',
                    'filepath': filepath,
                    'timestep': int(step)
                })

            # ============ 3. 去噪后混合（空间变化强度模式）============
            img_combined = img_denoised
            if mask is not None and x0 is not None:
                if use_spatial_varying and strength_mask is not None:
                    # 计算 t-1 时间步
                    if i < total_steps - 1:
                        ts_prev = torch.full((batch_size,), time_range[i + 1], device=device, dtype=torch.long)
                        x0_noised_t_prev = self.model.q_sample(x0, ts_prev)
                        x0_at_t_prev = x0 + strength_mask * (x0_noised_t_prev - x0)
                    else:
                        x0_at_t_prev = x0
                    img_combined = (1. - strength_mask) * x0_at_t_prev + strength_mask * img_denoised
                else:
                    # 硬边界模式下不需要额外处理
                    pass

                # 保存拼接后的图像（每N步）
                if save_intermediate and (i % self.save_every == 0 or i == total_steps - 1):
                    combined_image = self._decode_latent_to_image(img_combined)
                    filepath = self._save_image(combined_image, i, "3_combined", session_dir)
                    saved_images_info.append({
                        'step': i,
                        'stage': 'combined',
                        'filepath': filepath,
                        'timestep': int(step)
                    })

            # 更新img
            if use_spatial_varying and strength_mask is not None:
                img = img_combined
            else:
                img = img_denoised

            if index % 100 == 0 or index == total_steps - 1:
                intermediates['x_inter'].append(img)
                intermediates['pred_x0'].append(pred_x0)

        # 最终解码
        x_samples = self.model.decode_first_stage(img)

        print(f"\n📸 共保存了 {len(saved_images_info)} 张中间图像到: {session_dir}")

        return x_samples, intermediates, saved_images_info, session_dir


# 创建中间保存采样器
intermediate_sampler = IntermediateSavingSampler(ddim_sampler, controlnet_model)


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


def inpaint_with_intermediate_save(image, mask, prompt="high quality, detailed",
                                   steps=50, cfg_scale=9.0, seed=42,
                                   buffer_size=10, hed_feather=0,
                                   use_spatial_varying=False, strength_sigma=30.0,
                                   primary_mask=None, auxiliary_masks=None,
                                   custom_hed=None,
                                   save_every=10, save_intermediate=True):
    """
    使用 ControlNet HED 进行图像修复/补全，并保存中间图像

    Args:
        image: numpy数组 (H, W, 3)，范围 [0, 255]，uint8类型，RGB格式
        mask: numpy数组 (H, W)，float类型 (1=保留, 0=修复)
        prompt: 文本提示
        steps: 采样步数
        cfg_scale: CFG强度
        seed: 随机种子
        buffer_size: 缓冲区大小（像素）
        hed_feather: HED羽化宽度
        use_spatial_varying: 是否使用空间变化强度
        strength_sigma: 过渡带宽度（图像像素）
        primary_mask: 主物体mask
        auxiliary_masks: 辅助物体masks
        custom_hed: 自定义HED图
        save_every: 每N步保存中间图像
        save_intermediate: 是否保存中间图像

    Returns:
        result: 补全后的图像
        hed_filtered: 过滤后的HED边缘图
        mask_vis: 生成区可视化图
        soft_mask_vis: 空间变化强度可视化图
        saved_info: 保存的图像信息
        session_dir: 会话目录
    """
    # 更新采样器的保存间隔
    intermediate_sampler.save_every = save_every

    # 图像预处理
    img_normalized = image.astype(np.float32) / 127.5 - 1.0

    # 预处理修复区域
    img_uint8 = image.copy()
    mask_binary = (mask > 0.5).astype(np.uint8)

    if mask_binary.sum() < mask_binary.size:
        inpaint_mask = (1 - mask_binary) * 255
        img_for_detection = cv2.inpaint(img_uint8, inpaint_mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    else:
        img_for_detection = img_uint8

    # HED边缘提取与过滤
    use_custom_hed_flag = custom_hed is not None
    if use_custom_hed_flag:
        print("  📤 使用自定义 HED 图（跳过 mask 过滤和膨胀）")
        if len(custom_hed.shape) == 3:
            hed_map = cv2.cvtColor(custom_hed, cv2.COLOR_RGB2GRAY)
        else:
            hed_map = custom_hed.copy()
        if hed_map.shape[:2] != image.shape[:2]:
            hed_map = cv2.resize(hed_map, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        hed_map = hed_map.astype(np.uint8)
        hed_filtered = hed_map
    else:
        print("  🔍 自动提取 HED 图")
        hed_map = extract_hed(img_for_detection)

    # 定义三区域
    mask_gen = (1.0 - mask)
    mask_gen_uint8 = (mask_gen * 255).astype(np.uint8)

    # 构造缓冲区
    if primary_mask is not None:
        mask_for_hed_delete = primary_mask.astype(np.float32)
        print(f"  🎯 主物体+辅助物体模式: HED删除只针对主物体")
    else:
        mask_for_hed_delete = mask_gen

    mask_for_hed_uint8 = (mask_for_hed_delete * 255).astype(np.uint8)

    if buffer_size > 0:
        kernel_buffer = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (buffer_size * 2 + 1, buffer_size * 2 + 1)
        )
        mask_buffer_uint8 = cv2.dilate(mask_for_hed_uint8, kernel_buffer, iterations=1)
    else:
        mask_buffer_uint8 = mask_for_hed_uint8

    # 从缓冲区中排除辅助物体区域
    if auxiliary_masks is not None and len(auxiliary_masks) > 0:
        aux_combined = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        for aux_mask in auxiliary_masks:
            aux_combined = np.maximum(aux_combined, (aux_mask > 0.5).astype(np.uint8))
        mask_buffer_uint8 = mask_buffer_uint8 * (1 - aux_combined)
        print(f"  ➕ 保护辅助物体 HED: {len(auxiliary_masks)} 个辅助物体区域被排除")

    mask_buffer = mask_buffer_uint8.astype(np.float32) / 255.0

    print(f"  📐 区域统计: 总生成区={mask_gen.sum():.0f}px, HED删除区={mask_buffer.sum():.0f}px, buffer={buffer_size}px")

    # 过滤HED边缘
    if not use_custom_hed_flag:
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
            print(f"  🌊 HED 羽化: {feather_kernel}（核大小），边缘渐变过渡")
        else:
            hed_filtered = hed_map.copy()
            hed_filtered[mask_buffer > 0.5] = 0

        # 辅助物体区域 HED 边缘加强
        if auxiliary_masks is not None and len(auxiliary_masks) > 0:
            aux_region = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
            for aux_mask in auxiliary_masks:
                aux_region = np.maximum(aux_region, aux_mask.astype(np.float32))

            hed_boost_factor = 1.5
            hed_aux_boosted = hed_filtered.astype(np.float32) * hed_boost_factor
            hed_aux_boosted = np.clip(hed_aux_boosted, 0, 255).astype(np.uint8)

            aux_mask_bool = aux_region > 0.5
            hed_filtered[aux_mask_bool] = hed_aux_boosted[aux_mask_bool]
            print(f"  💪 辅助物体 HED 加强: {hed_boost_factor}x")

    # 转为3通道
    control = np.stack([hed_filtered] * 3, axis=-1).astype(np.float32) / 255.0

    # 转换为PyTorch张量
    img_tensor = torch.from_numpy(img_normalized).float().to(DEVICE)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

    mask_tensor = torch.from_numpy(mask).float().to(DEVICE)
    mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)

    control_tensor = torch.from_numpy(control).float().to(DEVICE)
    control_tensor = control_tensor.permute(2, 0, 1).unsqueeze(0)

    # 编码到潜在空间
    with torch.no_grad():
        encoder_posterior = controlnet_model.encode_first_stage(img_tensor)
        x0_latent = controlnet_model.get_first_stage_encoding(encoder_posterior)

        mask_latent = torch.nn.functional.interpolate(
            mask_tensor,
            size=(IMAGE_SIZE // 8, IMAGE_SIZE // 8),
            mode='nearest'
        )
        mask_latent = mask_latent.repeat(1, x0_latent.shape[1], 1, 1)

    # 准备条件嵌入
    text_embedding = controlnet_model.get_learned_conditioning([prompt])
    unconditional_embedding = controlnet_model.get_learned_conditioning([""])
    controlnet_model.control_scales = [1.0] * 13

    cond = {"c_concat": [control_tensor], "c_crossattn": [text_embedding]}
    un_cond = {"c_concat": [control_tensor], "c_crossattn": [unconditional_embedding]}

    # 采样
    seed_everything(seed)

    # 将图像空间像素转换为潜在空间像素（÷8）
    strength_sigma_latent = strength_sigma / 8.0

    spatial_text = f"启用（σ={strength_sigma}px → 潜在空间{strength_sigma_latent:.1f}）" if use_spatial_varying else "禁用"
    print(f"  📐 生成模式: 缓冲区={buffer_size}px")
    print(f"  🌊🎯 空间变化强度: {spatial_text}")
    print(f"  📸 中间图像保存: {'启用' if save_intermediate else '禁用'}, 每 {save_every} 步")

    with torch.no_grad():
        x_samples, intermediates, saved_info, session_dir = intermediate_sampler.sample_with_intermediate_save(
            S=steps,
            batch_size=1,
            shape=(4, IMAGE_SIZE // 8, IMAGE_SIZE // 8),
            conditioning=cond,
            mask=mask_latent,
            x0=x0_latent,
            unconditional_conditioning=un_cond,
            unconditional_guidance_scale=cfg_scale,
            verbose=False,
            save_intermediate=save_intermediate,
            use_spatial_varying=use_spatial_varying,
            strength_sigma=strength_sigma_latent,
        )

    # 后处理
    result = x_samples.cpu().numpy()[0]
    result = np.transpose(result, (1, 2, 0))
    result = ((result + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    # 生成区可视化
    mask_vis = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    mask_vis[:, :, 2] = 100  # 蓝色背景
    buffer_only = (mask_buffer > 0.5) & (mask_gen < 0.5)
    mask_vis[buffer_only, 0] = 255
    mask_vis[buffer_only, 1] = 255
    mask_vis[buffer_only, 2] = 0
    mask_vis[mask_gen > 0.5, 0] = 255
    mask_vis[mask_gen > 0.5, 1] = 0
    mask_vis[mask_gen > 0.5, 2] = 0

    # 空间变化强度可视化
    if use_spatial_varying:
        mask_binary_for_soft = (mask_gen > 0.5).astype(np.uint8)
        mask_latent_size = cv2.resize(mask_binary_for_soft, (IMAGE_SIZE // 8, IMAGE_SIZE // 8),
                                      interpolation=cv2.INTER_NEAREST)

        dist_from_gen = ndimage.distance_transform_edt(1 - mask_latent_size)
        sigma_latent = strength_sigma / 8.0
        strength_latent = np.clip(dist_from_gen / sigma_latent, 0, 1)
        strength_latent = 1.0 - strength_latent
        strength_latent[mask_latent_size > 0.5] = 1.0

        strength_image = cv2.resize(strength_latent, (IMAGE_SIZE, IMAGE_SIZE),
                                    interpolation=cv2.INTER_LINEAR)

        strength_uint8 = (strength_image * 255).clip(0, 255).astype(np.uint8)
        soft_mask_vis = cv2.applyColorMap(strength_uint8, cv2.COLORMAP_JET)
        soft_mask_vis = cv2.cvtColor(soft_mask_vis, cv2.COLOR_BGR2RGB)
    else:
        hard_mask_uint8 = ((1.0 - mask_gen) * 255).clip(0, 255).astype(np.uint8)
        soft_mask_vis = cv2.applyColorMap(hard_mask_uint8, cv2.COLORMAP_JET)
        soft_mask_vis = cv2.cvtColor(soft_mask_vis, cv2.COLOR_BGR2RGB)

    return result, hed_filtered, mask_vis, soft_mask_vis, saved_info, session_dir


# ==================== Gradio 界面逻辑 ====================

class AppState:
    """应用状态管理类"""

    def __init__(self):
        self.original_image = None
        self.resized_image = None
        self.current_mask = None
        self.primary_object = None
        self.auxiliary_objects = []
        self.transform_info = None
        self.detection_results = None
        self.annotated_image = None


app_state = AppState()


def process_upload(image):
    """处理图像上传事件"""
    if image is None:
        return None, None, "请先上传图像"

    resized, transform_info = resize_image_keep_aspect(image, IMAGE_SIZE)

    app_state.original_image = image
    app_state.resized_image = resized
    app_state.transform_info = transform_info
    app_state.current_mask = None
    app_state.primary_object = None
    app_state.auxiliary_objects = []
    app_state.detection_results = None
    app_state.annotated_image = None

    return resized, None, "✅ 图像已上传！请设置置信度阈值并点击'检测物体'按钮"


def process_detect(conf_threshold):
    """处理物体检测事件"""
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
    app_state.primary_object = None
    app_state.auxiliary_objects = []

    return annotated_img, None, info


def process_click(evt: gr.SelectData):
    """处理图像点击事件"""
    if app_state.resized_image is None:
        return app_state.resized_image, None, "请先上传图像"

    if app_state.detection_results is None:
        return app_state.resized_image, None, "请先点击'检测物体'按钮"

    x, y = int(evt.index[0]), int(evt.index[1])

    masks = app_state.detection_results['masks']
    classes = app_state.detection_results['classes']
    confs = app_state.detection_results['confs']

    clicked_mask = None
    clicked_idx = -1

    mask_areas = [(i, np.sum(mask > 0.5)) for i, mask in enumerate(masks)]
    mask_areas_sorted = sorted(mask_areas, key=lambda x: x[1])

    for i, area in mask_areas_sorted:
        mask = masks[i]
        if mask[y, x] > 0.5:
            clicked_mask = mask
            clicked_idx = i
            break

    if clicked_mask is None:
        total_count = (1 if app_state.primary_object else 0) + len(app_state.auxiliary_objects)
        if total_count > 0:
            return _create_selection_visualization(), None, _get_selection_info("")
        return app_state.annotated_image, None, f"点击位置 ({x}, {y}) 没有检测到物体"

    class_name = yolo_model.names[int(classes[clicked_idx])]
    confidence = confs[clicked_idx]
    binary_mask = (clicked_mask > 0.5).astype(np.uint8)

    # 检查是否点击的是主物体
    if app_state.primary_object is not None:
        pri_mask, pri_name, pri_conf = app_state.primary_object
        if np.array_equal(pri_mask, binary_mask):
            app_state.primary_object = None
            action = f"❌ 已取消主物体: {class_name}"
            if len(app_state.auxiliary_objects) > 0:
                app_state.primary_object = app_state.auxiliary_objects.pop(0)
                new_pri_name = app_state.primary_object[1]
                action += f"\n🔄 {new_pri_name} 升级为主物体"
            _update_combined_mask()
            return _create_selection_visualization(), None, _get_selection_info(action)

    # 检查是否点击的是辅助物体
    for i, (aux_mask, aux_name, aux_conf) in enumerate(app_state.auxiliary_objects):
        if np.array_equal(aux_mask, binary_mask):
            app_state.auxiliary_objects.pop(i)
            action = f"❌ 已取消辅助物体: {class_name}"
            _update_combined_mask()
            return _create_selection_visualization(), None, _get_selection_info(action)

    # 新物体
    if app_state.primary_object is None:
        app_state.primary_object = (binary_mask, class_name, confidence)
        action = f"🎯 已设为主物体: {class_name} (置信度: {confidence:.2f})"
    else:
        app_state.auxiliary_objects.append((binary_mask, class_name, confidence))
        action = f"➕ 已添加辅助物体: {class_name} (置信度: {confidence:.2f})"

    _update_combined_mask()
    return _create_selection_visualization(), None, _get_selection_info(action)


def _update_combined_mask():
    """更新合并后的 mask"""
    if app_state.primary_object is None and len(app_state.auxiliary_objects) == 0:
        app_state.current_mask = None
        return

    combined_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)

    if app_state.primary_object is not None:
        combined_mask = np.maximum(combined_mask, app_state.primary_object[0])

    for aux_mask, _, _ in app_state.auxiliary_objects:
        combined_mask = np.maximum(combined_mask, aux_mask)

    app_state.current_mask = combined_mask


def _get_selection_info(action):
    """获取选择状态信息"""
    lines = []
    if action:
        lines.append(action)
        lines.append("")

    if app_state.primary_object is not None:
        pri_name = app_state.primary_object[1]
        lines.append(f"🎯 主物体: {pri_name}（HED边缘删除，缓冲区中心）")

    if len(app_state.auxiliary_objects) > 0:
        aux_names = [name for _, name, _ in app_state.auxiliary_objects]
        lines.append(f"➕ 辅助物体: {', '.join(aux_names)}（保留HED边缘）")

    total = (1 if app_state.primary_object else 0) + len(app_state.auxiliary_objects)
    if total > 0:
        lines.append("")
        lines.append(f"📦 共选中 {total} 个物体")
        lines.append("💡 点击可添加/取消，点击'清除选择'重新选择")
    else:
        lines.append("请点击要删除的物体（第一个为主物体）")

    return "\n".join(lines)


def _create_selection_visualization():
    """创建选中物体的可视化图像"""
    if app_state.resized_image is None:
        return None

    vis_img = app_state.resized_image.copy()

    if app_state.primary_object is None and len(app_state.auxiliary_objects) == 0:
        return app_state.annotated_image if app_state.annotated_image is not None else vis_img

    if app_state.primary_object is not None:
        mask = app_state.primary_object[0]
        mask_binary = (mask > 0.5).astype(np.uint8)
        red_overlay = np.zeros_like(vis_img)
        red_overlay[:, :] = (255, 0, 0)
        vis_img[mask_binary == 1] = (
            vis_img[mask_binary == 1] * 0.5 + red_overlay[mask_binary == 1] * 0.5
        ).astype(np.uint8)

    for aux_mask, _, _ in app_state.auxiliary_objects:
        aux_binary = (aux_mask > 0.5).astype(np.uint8)
        blue_overlay = np.zeros_like(vis_img)
        blue_overlay[:, :] = (0, 100, 255)
        vis_img[aux_binary == 1] = (
            vis_img[aux_binary == 1] * 0.7 + blue_overlay[aux_binary == 1] * 0.3
        ).astype(np.uint8)

    return vis_img


def clear_selection():
    """清除所有选中的物体"""
    app_state.primary_object = None
    app_state.auxiliary_objects = []
    app_state.current_mask = None

    if app_state.annotated_image is not None:
        return app_state.annotated_image, None, "已清除所有选择\n\n请点击要删除的物体（第一个为主物体）"
    elif app_state.resized_image is not None:
        return app_state.resized_image, None, "已清除所有选择，请先检测物体"
    else:
        return None, None, "请先上传图像"


def process_inpaint(prompt, steps, cfg_scale, seed, gen_expand, expand_feather, buffer_size,
                    use_spatial_varying, strength_sigma, use_custom_hed, custom_hed_image,
                    save_every, save_intermediate):
    """处理图像修复/补全事件"""
    if app_state.resized_image is None:
        return None, None, None, None, None, None, None, None, "请先上传图像"

    if app_state.current_mask is None:
        return None, None, None, None, None, None, None, None, "请先点击物体以生成mask"

    # 获取主物体 mask
    primary_mask = None
    auxiliary_masks = None
    if app_state.primary_object is not None:
        primary_mask = app_state.primary_object[0].astype(np.float32)
        aux_count = len(app_state.auxiliary_objects)
        if aux_count > 0:
            auxiliary_masks = [aux[0].astype(np.float32) for aux in app_state.auxiliary_objects]
            aux_names = [aux[1] for aux in app_state.auxiliary_objects]
            print(f"  🎯 主物体: {app_state.primary_object[1]}，辅助物体: {', '.join(aux_names)}")
        else:
            print(f"  🎯 主物体: {app_state.primary_object[1]}")

    # 反转mask
    original_mask_gen = app_state.current_mask.astype(np.float32)
    mask_for_inpaint = 1 - original_mask_gen

    # 生成区外扩
    gen_expand = float(gen_expand)
    expand_feather = float(expand_feather)

    if gen_expand > 0:
        kernel_size = int(gen_expand * 2 + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel_size = max(3, kernel_size)

        mask_gen_uint8 = (original_mask_gen * 255).astype(np.uint8)
        kernel_expand = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask_gen_expanded = cv2.dilate(mask_gen_uint8, kernel_expand, iterations=1)
        mask_expanded_binary = mask_gen_expanded.astype(np.float32) / 255.0

        # 外扩时避开辅助物体区域
        if auxiliary_masks is not None and len(auxiliary_masks) > 0:
            aux_combined = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
            for aux_mask in auxiliary_masks:
                aux_combined = np.maximum(aux_combined, aux_mask.astype(np.float32))

            expand_part = mask_expanded_binary - original_mask_gen
            expand_part = np.clip(expand_part, 0, 1)
            expand_part_protected = expand_part * (1 - aux_combined)
            mask_expanded_binary = original_mask_gen + expand_part_protected
            mask_expanded_binary = np.clip(mask_expanded_binary, 0, 1)

        mask_for_inpaint = 1 - mask_expanded_binary
        print(f"  🔄 生成区外扩: {gen_expand}px")

    # 处理自定义 HED
    custom_hed = None
    if use_custom_hed and custom_hed_image is not None:
        custom_hed = custom_hed_image
        print("  📤 使用自定义 HED 图")

    # 主物体 mask 也需要外扩
    primary_mask_for_hed = primary_mask
    if gen_expand > 0 and primary_mask is not None:
        kernel_size = int(gen_expand * 2 + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel_size = max(3, kernel_size)
        pri_mask_uint8 = (primary_mask * 255).astype(np.uint8)
        kernel_expand = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        pri_mask_expanded = cv2.dilate(pri_mask_uint8, kernel_expand, iterations=1)
        primary_mask_for_hed = pri_mask_expanded.astype(np.float32) / 255.0

    start_time = time.time()
    hed_feather = int(expand_feather)

    result, control_map, mask_vis, soft_mask_vis, saved_info, session_dir = inpaint_with_intermediate_save(
        app_state.resized_image,
        mask_for_inpaint,
        prompt=prompt,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        buffer_size=buffer_size,
        hed_feather=hed_feather,
        use_spatial_varying=use_spatial_varying,
        strength_sigma=strength_sigma,
        primary_mask=primary_mask_for_hed,
        auxiliary_masks=auxiliary_masks,
        custom_hed=custom_hed,
        save_every=save_every,
        save_intermediate=save_intermediate,
    )

    elapsed = time.time() - start_time

    # ========== 创建 mask 可视化图 ==========
    gen_mask = 1 - mask_for_inpaint

    img_with_mask = app_state.resized_image.copy()
    img_with_mask[gen_mask > 0.5] = 0

    mask_binary = np.ones((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8) * 255
    mask_binary[gen_mask > 0.5] = 0

    # ========== 创建 256x256 配对图像 ==========
    TARGET_256 = 256
    img_256 = cv2.resize(app_state.resized_image, (TARGET_256, TARGET_256), interpolation=cv2.INTER_LANCZOS4)

    gen_mask_uint8 = (gen_mask * 255).astype(np.uint8)
    gen_mask_256 = cv2.resize(gen_mask_uint8, (TARGET_256, TARGET_256), interpolation=cv2.INTER_NEAREST)
    gen_mask_256 = (gen_mask_256 > 127).astype(np.uint8) * 255
    mask_256 = 255 - gen_mask_256
    mask_256_rgb = np.stack([mask_256] * 3, axis=-1)

    # 构造状态信息
    gen_expand_text = f"生成区外扩: {gen_expand}px\n" if gen_expand > 0 else ""
    hed_feather_text = f"HED羽化: {hed_feather}\n" if hed_feather > 0 else ""
    spatial_text = f"空间变化强度: σ={strength_sigma}\n" if use_spatial_varying else ""
    hed_text = "HED: 自定义\n" if use_custom_hed and custom_hed_image is not None else ""

    saved_count = len(saved_info) if saved_info else 0

    info_lines = [
        f"✅ 生成完成！",
        f"耗时: {elapsed:.2f} 秒",
        f"步数: {steps}",
        f"CFG: {cfg_scale}",
        f"种子: {seed}",
    ]

    if gen_expand > 0:
        info_lines.append(f"生成区外扩: {gen_expand}px")
    info_lines.append(f"缓冲区: {buffer_size}px")
    if hed_feather > 0:
        info_lines.append(f"HED羽化: {hed_feather}")
    if use_custom_hed and custom_hed_image is not None:
        info_lines.append("HED: 自定义")
    if use_spatial_varying:
        info_lines.append(f"空间变化强度: σ={strength_sigma}")

    info_lines.append("")
    info_lines.append("📸 中间图像保存:")
    if save_intermediate and session_dir:
        info_lines.append(f"  目录: {session_dir}")
        info_lines.append(f"  数量: {saved_count} 张")
        info_lines.append(f"  间隔: 每 {save_every} 步")
    else:
        info_lines.append("  未启用")

    info = "\n".join(info_lines)

    return result, control_map, mask_vis, soft_mask_vis, img_with_mask, mask_binary, img_256, mask_256_rgb, info


def reset_state():
    """重置应用状态"""
    app_state.original_image = None
    app_state.resized_image = None
    app_state.current_mask = None
    app_state.primary_object = None
    app_state.auxiliary_objects = []
    app_state.transform_info = None
    app_state.detection_results = None
    app_state.annotated_image = None

    return None, None, None, None, None, None, None, None, None, None, "已重置，请上传新图像"


# ==================== 创建 Gradio 界面 ====================

with gr.Blocks(title="ControlNet 物体擦除与修复 - 中间图像保存") as demo:
    gr.Markdown("""
    # 🎨 ControlNet 物体擦除与图像补全 - 中间图像保存版
    
    **新功能：** 保存补全过程的中间图像
    - 每 N 个时间步保存一次潜空间解码图像
    - 保存内容：原图加噪 → 去噪后 → mask拼接后
    - 方便分析扩散过程和调试
    
    **模型：** YOLO11-seg + ControlNet-HED
    """)

    with gr.Row():
        # ========== 左侧列：输入和参数 ==========
        with gr.Column(scale=1):
            # ---------- 1. 上传图像 ----------
            gr.Markdown("### 1️⃣ 上传图像")
            input_image = gr.Image(
                label="上传图像",
                type="numpy",
                sources=["upload"],
                interactive=True
            )

            # ---------- 2. 检测物体 ----------
            gr.Markdown("### 2️⃣ 检测物体")
            conf_threshold = gr.Slider(
                label="检测颗粒度（置信度阈值）",
                minimum=0.1,
                maximum=0.9,
                value=0.25,
                step=0.05,
                info="越低检测越多物体，越高检测越精确"
            )
            detect_btn = gr.Button("🔍 检测物体", variant="primary", size="lg")

            # ---------- 3. 点击选择物体 ----------
            gr.Markdown("### 3️⃣ 点击要擦除的物体（支持多选）")
            click_image = gr.Image(
                label="点击绿框内的物体（可多选，再次点击取消）",
                type="numpy",
                interactive=True
            )
            clear_selection_btn = gr.Button("🗑️ 清除选择", variant="secondary", size="sm")

            # ---------- 4. 修复参数 ----------
            gr.Markdown("### 4️⃣ 修复参数")
            prompt = gr.Textbox(
                label="文本提示（可选）",
                value="high quality, detailed, natural",
                placeholder="描述修复后的期望效果"
            )

            with gr.Row():
                steps = gr.Slider(
                    label="采样步数",
                    minimum=10,
                    maximum=200,
                    value=50,
                    step=1
                )
                cfg_scale = gr.Slider(
                    label="CFG Scale",
                    minimum=1.0,
                    maximum=80.0,
                    value=9.0,
                    step=0.5
                )

            # ---------- 5. 生成参数 ----------
            gr.Markdown("### 5️⃣ 生成参数")
            with gr.Row():
                gen_expand = gr.Slider(
                    label="生成区外扩（像素）",
                    minimum=0,
                    maximum=50,
                    value=0,
                    step=1,
                    info="向外扩大生成区域（推荐 3-10）"
                )
                expand_feather = gr.Slider(
                    label="HED 羽化",
                    minimum=0,
                    maximum=101,
                    value=0,
                    step=2,
                    info="HED 边缘渐变过渡（高斯核大小）"
                )
            with gr.Row():
                buffer_size = gr.Slider(
                    label="缓冲区大小",
                    minimum=0,
                    maximum=80,
                    value=10,
                    step=2,
                    info="HED边缘删除范围（5-10px）"
                )

            # ---------- 6. 自定义 HED ----------
            gr.Markdown("### 6️⃣ 自定义 HED（可选）")
            with gr.Row():
                use_custom_hed = gr.Checkbox(
                    label="✨ 使用自定义 HED 图",
                    value=False,
                    scale=1
                )
            custom_hed_image = gr.Image(
                label="📤 上传自定义 HED 边缘图",
                type="numpy",
                sources=["upload", "clipboard"],
                height=120
            )

            # ---------- 7. 空间变化强度 ----------
            gr.Markdown("### 7️⃣ 空间变化强度")
            with gr.Row():
                use_spatial_varying = gr.Checkbox(
                    label="启用",
                    value=False,
                    info="过渡区线性强度加噪+去噪"
                )
                strength_sigma = gr.Slider(
                    label="过渡宽度 σ (像素)",
                    minimum=0,
                    maximum=200,
                    value=80,
                    step=8,
                    info="从生成区边界向保留区延伸的距离"
                )

            # ---------- 8. 中间图像保存设置 ----------
            gr.Markdown("### 8️⃣ 中间图像保存设置")
            with gr.Row():
                save_intermediate = gr.Checkbox(
                    label="📸 保存中间图像",
                    value=True,
                    info="启用后将保存每个采样步骤的图像"
                )
                save_every = gr.Slider(
                    label="保存间隔（每N步）",
                    minimum=1,
                    maximum=50,
                    value=10,
                    step=1,
                    info="每隔N个时间步保存一次"
                )

            # ---------- 操作按钮 ----------
            inpaint_btn = gr.Button("🚀 开始生成", variant="primary", size="lg")
            reset_btn = gr.Button("🔄 重置", variant="secondary")

            # ---------- 随机种子 ----------
            seed = gr.Number(
                label="随机种子",
                value=42,
                precision=0
            )

        # ========== 右侧列：输出 ==========
        with gr.Column(scale=1):
            gr.Markdown("### 📊 生成结果")
            output_image = gr.Image(
                label="生成结果",
                type="numpy"
            )

            control_image = gr.Image(
                label="HED控制图",
                type="numpy"
            )

            gr.Markdown("### 🎭 Mask 可视化")
            with gr.Row():
                img_with_mask_image = gr.Image(
                    label="原图+Mask（黑色=生成区）",
                    type="numpy"
                )
                mask_binary_image = gr.Image(
                    label="Mask图（黑=生成，白=保留）",
                    type="numpy"
                )

            gr.Markdown("### 📦 256x256 配对图像（可下载）")
            gr.Markdown("*256像素的原图和mask是完全对应的，右键可保存下载*")
            with gr.Row():
                img_256_image = gr.Image(
                    label="256x256 原图",
                    type="numpy",
                    show_download_button=True
                )
                mask_256_image = gr.Image(
                    label="256x256 Mask（黑=生成，白=保留）",
                    type="numpy",
                    show_download_button=True
                )

            gr.Markdown("### 🎯 区域可视化")
            with gr.Row():
                mask_vis_image = gr.Image(
                    label="生成区可视化（红=生成区，黄=缓冲区，蓝=保留区）",
                    type="numpy"
                )
                soft_mask_vis_image = gr.Image(
                    label="空间变化噪音图（启用时显示过渡区）",
                    type="numpy"
                )

            status_text = gr.Textbox(
                label="状态 / 中间图像信息",
                value="请上传图像开始",
                lines=10
            )

    # ==================== 事件绑定 ====================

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

    clear_selection_btn.click(
        fn=clear_selection,
        inputs=[],
        outputs=[click_image, output_image, status_text]
    )

    inpaint_btn.click(
        fn=process_inpaint,
        inputs=[prompt, steps, cfg_scale, seed, gen_expand, expand_feather, buffer_size,
                use_spatial_varying, strength_sigma, use_custom_hed, custom_hed_image,
                save_every, save_intermediate],
        outputs=[output_image, control_image, mask_vis_image, soft_mask_vis_image,
                 img_with_mask_image, mask_binary_image, img_256_image, mask_256_image, status_text]
    )

    reset_btn.click(
        fn=reset_state,
        inputs=[],
        outputs=[input_image, click_image, output_image, control_image,
                 mask_vis_image, soft_mask_vis_image, img_with_mask_image,
                 mask_binary_image, img_256_image, mask_256_image, status_text]
    )

    gr.Markdown("""
    ---
    ## 📐 参数说明
    
    | 参数 | 说明 | 推荐值 |
    |------|------|--------|
    | **生成区外扩** | 扩大生成区域（像素） | 3-10 |
    | **HED 羽化** | HED 边缘渐变过渡（核大小） | 21-41 |
    | **缓冲区大小** | HED边缘删除范围 | 5-10px |
    | **自定义 HED** | 上传自己的边缘图 | 可选 |
    | **空间变化强度** | 过渡区线性强度加噪+去噪 | σ=80px |
    | **中间图像保存** | 保存扩散过程中间状态 | 每10步 |
    
    ## 📸 中间图像说明
    
    | 文件名 | 说明 | 格式 |
    |--------|------|------|
    | `step_XXXX_1_x0_noised.png` | 原图加噪后，**生成区涂黑**，只显示保留区 | RGB |
    | `step_XXXX_2_denoised.png` | 去噪后，**只显示生成区形状**，其余透明 | RGBA |
    | `step_XXXX_3_combined.png` | mask拼接后的完整图像（保留区+生成区） | RGB |
    
    **图像处理说明：**
    - `1_x0_noised`: 保留区显示加噪后的原图，生成区为黑色
    - `2_denoised`: 只有生成区有像素，其余部分完全透明（可叠加使用）
    - `3_combined`: 完整的拼接结果，无透明通道
    
    **时间步说明：**
    - step 越小，离最终结果越近（噪声越少）
    - step=0 附近的图像接近最终结果
    - step 大的图像噪声更多
    
    **中间图像保存路径：** `./intermediate_images/session_YYYYMMDD_HHMMSS/`
    
    **支持的物体类别：** YOLO COCO 80类（人、车、动物、家具、电子产品等）
    """)


# ==================== 启动服务 ====================
if __name__ == "__main__":
    # 确保保存目录存在
    os.makedirs(INTERMEDIATE_SAVE_DIR, exist_ok=True)

    demo.launch(
        server_name="127.0.0.1",
        server_port=7861,  # 使用不同端口避免冲突
        share=False
    )
