"""
Gradio 交互式物体擦除和图像补全界面

功能：
1. 上传图像
2. 点击图像上的物体，YOLO自动识别并生成mask
3. 使用ControlNet HED进行图像补全
4. 显示补全结果

依赖：
pip install gradio ultralytics opencv-python torch numpy pillow
"""

from annotator.hed_opencv import HEDDetector
import gradio as gr
import torch
import numpy as np
import cv2
from ultralytics import YOLO
from cldm.model import create_model, load_state_dict
from cldm.ddim_hacked import DDIMSampler
from soft_mask_utils import SoftMaskSampler, create_soft_mask_from_binary  # 新增：Soft Mask 采样器和工具函数
from pytorch_lightning import seed_everything
import time

# ==================== 全局配置 ====================
MODEL_CONFIG = './models/cldm_v15.yaml'
MODEL_WEIGHT = './models/control_sd15_hed.pth'
YOLO_MODEL = 'yolo11n-seg.pt'
IMAGE_SIZE = 512
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ==================== 加载模型 ====================
print("正在加载模型...")

# 加载 ControlNet
print("  加载 ControlNet HED 模型...")
controlnet_model = create_model(MODEL_CONFIG).cpu()
controlnet_model.load_state_dict(load_state_dict(MODEL_WEIGHT, location=DEVICE))
controlnet_model = controlnet_model.to(DEVICE)
ddim_sampler = DDIMSampler(controlnet_model)
soft_mask_sampler = SoftMaskSampler(ddim_sampler)  # 新增：Soft Mask 采样器
print("  ✅ ControlNet 加载完成")

# 加载 YOLO 分割模型
print("  加载 YOLO 分割模型...")
yolo_model = YOLO(YOLO_MODEL)
print("  ✅ YOLO 加载完成")

# 加载 HED 检测器
print("  加载 HED 检测器...")
hed_detector = HEDDetector()
print("  ✅ HED 加载完成")

print("✅ 所有模型加载完成！\n")


# ==================== 工具函数 ====================
def extract_hed(img_uint8):
    """提取 HED 软边缘"""
    return hed_detector(img_uint8)


def resize_image_keep_aspect(img, target_size=512):
    """保持宽高比调整图像"""
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    # 创建正方形画布
    canvas = np.ones((target_size, target_size, 3), dtype=np.uint8) * 255
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = img_resized

    return canvas, (x_offset, y_offset, new_w, new_h)


def detect_all_objects(image, conf_threshold=0.25):
    """
    使用YOLO检测图像中的所有物体

    Args:
        image: numpy数组 (H, W, 3)
        conf_threshold: 置信度阈值

    Returns:
        detection_results: 检测结果字典
        annotated_image: 标注后的图像
        object_choices: 物体选择列表
    """
    h, w = image.shape[:2]

    # YOLO分割推理，设置置信度阈值
    results = yolo_model(image, conf=conf_threshold, verbose=False)

    if len(results) == 0 or results[0].masks is None:
        return None, image, [], "未检测到任何物体，请降低置信度阈值"

    # 获取所有masks
    masks = results[0].masks.data.cpu().numpy()  # (N, H, W)
    boxes = results[0].boxes.xyxy.cpu().numpy()  # (N, 4)
    classes = results[0].boxes.cls.cpu().numpy()  # (N,)
    confs = results[0].boxes.conf.cpu().numpy()  # (N,)

    # 调整mask大小到原图
    masks_resized = []
    for mask in masks:
        mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
        masks_resized.append(mask_resized)

    # 构建检测结果
    detection_results = {
        'masks': masks_resized,
        'boxes': boxes,
        'classes': classes,
        'confs': confs
    }

    # 创建标注图像
    annotated_img = image.copy()
    object_choices = []

    for i, (box, cls, conf) in enumerate(zip(boxes, classes, confs)):
        class_name = yolo_model.names[int(cls)]
        x1, y1, x2, y2 = box.astype(int)

        # 绘制边界框
        color = (0, 255, 0)  # 绿色
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)

        # 绘制标签
        label = f"{i+1}. {class_name} {conf:.2f}"
        cv2.putText(annotated_img, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # 添加到选择列表
        object_choices.append(f"{i+1}. {class_name} (置信度: {conf:.2f})")

    info = f"✅ 检测到 {len(object_choices)} 个物体！请从下拉菜单选择要擦除的物体"

    return detection_results, annotated_img, object_choices, info


def inpaint_with_controlnet(image, mask, prompt="high quality, detailed",
                            steps=50, cfg_scale=9.0, seed=42,
                            buffer_size=10, two_stage=False, custom_hed=None):
    """
    使用ControlNet HED进行图像修复（只生成原始结果，不含后处理）

    Args:
        image: numpy数组 (H, W, 3)，范围 [0, 255]
        mask: numpy数组 (H, W)，1=保留，0=修复
        prompt: 文本提示
        steps: 采样步数
        cfg_scale: CFG引导强度
        seed: 随机种子
        dilation_size: 膨胀核大小（扩大修复边界）
        two_stage: 两阶段补全（先补全HED图，再用完整HED引导补全原图）
        custom_hed: 自定义HED图（可选），如果提供则直接使用，不自动提取

    Returns:
        raw_result: numpy数组 (H, W, 3)，原始生成结果（未经后处理）
        control_map: HED控制图
    """
    # 1. 转换图像到 [-1, 1]
    img_normalized = image.astype(np.float32) / 127.5 - 1.0

    # 2. 预处理：填充修复区域，避免边界被检测
    img_uint8 = image.copy()
    mask_binary = (mask > 0.5).astype(np.uint8)

    if mask_binary.sum() < mask_binary.size:
        inpaint_mask = (1 - mask_binary) * 255
        img_for_detection = cv2.inpaint(img_uint8, inpaint_mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    else:
        img_for_detection = img_uint8

    # 3. 提取或使用自定义HED控制图
    if custom_hed is not None:
        print("  使用自定义 HED 图")
        # 处理自定义 HED 图
        if custom_hed.ndim == 3:
            # 如果是 RGB，转为灰度
            hed_map = cv2.cvtColor(custom_hed, cv2.COLOR_RGB2GRAY)
        else:
            hed_map = custom_hed

        # 确保尺寸匹配
        if hed_map.shape[:2] != image.shape[:2]:
            hed_map = cv2.resize(hed_map, (image.shape[1], image.shape[0]))

        # 确保是 uint8 类型
        if hed_map.dtype != np.uint8:
            hed_map = (hed_map * 255).clip(0, 255).astype(np.uint8)
    else:
        print("  自动提取 HED 图")
        hed_map = extract_hed(img_for_detection)

    # 4. 三区域定义（关键！）
    # 生成区：原始 mask（需要补全的区域）
    # 缓冲区：生成区膨胀 buffer_size px（结构保护，HED 也要删除）
    # 融合区：缓冲区外（保留 HED 的区域，后处理时做 alpha blending）

    # 4.1 构造生成区（原始 mask）
    mask_gen = (1.0 - mask)  # 1=修复区域
    mask_gen_uint8 = (mask_gen * 255).astype(np.uint8)

    # 4.2 构造缓冲区（生成区膨胀 buffer_size）
    if buffer_size > 0:
        kernel_buffer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (buffer_size * 2 + 1, buffer_size * 2 + 1))
        mask_buffer_uint8 = cv2.dilate(mask_gen_uint8, kernel_buffer, iterations=1)
    else:
        mask_buffer_uint8 = mask_gen_uint8
    mask_buffer = mask_buffer_uint8.astype(np.float32) / 255.0

    print(f"  📐 三区域: 生成区={mask_gen.sum():.0f}px, 缓冲区={mask_buffer.sum():.0f}px, buffer={buffer_size}px")

    # 4.3 HED 过滤：生成区和缓冲区的 HED 都要删除，只保留融合区的 HED
    # mask_buffer: 1=需要删除HED的区域，0=保留HED的区域
    mask_keep_hed = 1.0 - mask_buffer  # 融合区：保留 HED

    # 4.4 使用 mask 过滤 HED 控制图
    if custom_hed is not None:
        print("  💡 使用完整的自定义 HED（不进行 mask 过滤）")
        if hed_map.ndim == 2:
            hed_control_base = np.stack([hed_map] * 3, axis=-1).astype(np.float32) / 255.0
        else:
            hed_control_base = hed_map.astype(np.float32) / 255.0
        hed_filtered = hed_map
    else:
        # 硬删除生成区和缓冲区的 HED（不用羽化！）
        if hed_map.ndim == 2:
            hed_filtered = hed_map.copy()
            hed_filtered[mask_buffer > 0.5] = 0  # 硬删除
            hed_control_base = np.stack([hed_filtered] * 3, axis=-1).astype(np.float32) / 255.0
        else:
            hed_filtered = hed_map.copy()
            hed_filtered[mask_buffer > 0.5] = 0
            hed_control_base = hed_filtered.astype(np.float32) / 255.0
        print(f"  🎨 HED 过滤: 删除生成区+缓冲区边缘，只保留融合区结构")

    # 用于生成的 mask（只在生成区生成，硬边界）
    mask_smooth = 1.0 - mask_gen  # 1=保留，0=修复

    # 4.6 两阶段补全：先补全HED图
    if two_stage:
        print("  [两阶段补全] 阶段1：补全 HED 边缘图...")

        # 将HED图作为要补全的图像
        hed_as_image = (hed_control_base * 255).astype(np.uint8)
        hed_normalized = hed_as_image.astype(np.float32) / 127.5 - 1.0

        # 转换为张量
        hed_tensor = torch.from_numpy(hed_normalized).float().to(DEVICE)
        hed_tensor = hed_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)

        mask_tensor_temp = torch.from_numpy(mask_smooth).float().to(DEVICE)
        mask_tensor_temp = mask_tensor_temp.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

        # 编码HED到潜在空间
        with torch.no_grad():
            hed_encoder_posterior = controlnet_model.encode_first_stage(hed_tensor)
            hed_x0_latent = controlnet_model.get_first_stage_encoding(hed_encoder_posterior)

            # 缩放mask到潜在空间
            hed_mask_latent = torch.nn.functional.interpolate(
                mask_tensor_temp,
                size=(IMAGE_SIZE // 8, IMAGE_SIZE // 8),
                mode='nearest'
            )
            hed_mask_latent = hed_mask_latent.repeat(1, hed_x0_latent.shape[1], 1, 1)

        # 准备条件（使用过滤后的HED作为控制）
        hed_prompt = "continuous edges, smooth lines, natural structure"
        hed_text_embedding = controlnet_model.get_learned_conditioning([hed_prompt])
        hed_unconditional_embedding = controlnet_model.get_learned_conditioning([""])

        controlnet_model.control_scales = [1.0] * 13

        hed_control_tensor = torch.from_numpy(hed_control_base).float().to(DEVICE)
        hed_control_tensor = hed_control_tensor.permute(2, 0, 1).unsqueeze(0)

        hed_cond = {
            "c_concat": [hed_control_tensor],
            "c_crossattn": [hed_text_embedding]
        }
        hed_un_cond = {
            "c_concat": [hed_control_tensor],
            "c_crossattn": [hed_unconditional_embedding]
        }

        # 补全HED图
        seed_everything(seed)
        with torch.no_grad():
            hed_samples, _ = ddim_sampler.sample(
                S=steps // 2,  # HED补全使用一半步数
                batch_size=1,
                shape=(4, IMAGE_SIZE // 8, IMAGE_SIZE // 8),
                conditioning=hed_cond,
                mask=hed_mask_latent,
                x0=hed_x0_latent,
                unconditional_conditioning=hed_un_cond,
                unconditional_guidance_scale=cfg_scale,
                verbose=False,
            )

            # 解码补全后的HED
            hed_completed = controlnet_model.decode_first_stage(hed_samples)

        # 转换为numpy数组
        hed_completed_np = hed_completed.cpu().numpy()[0]
        hed_completed_np = np.transpose(hed_completed_np, (1, 2, 0))
        hed_completed_np = ((hed_completed_np + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

        # 转换为灰度并归一化
        if hed_completed_np.shape[2] == 3:
            hed_completed_gray = cv2.cvtColor(hed_completed_np, cv2.COLOR_RGB2GRAY)
        else:
            hed_completed_gray = hed_completed_np[:, :, 0]

        # 使用补全后的HED作为新的控制图
        control = np.stack([hed_completed_gray] * 3, axis=-1).astype(np.float32) / 255.0
        hed_filtered = hed_completed_gray  # 用于返回显示

        print(f"  [两阶段补全] 阶段1完成，使用补全后的HED引导原图补全")
    else:
        control = hed_control_base

    # 5. 转换为张量
    img_tensor = torch.from_numpy(img_normalized).float().to(DEVICE)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)

    mask_tensor = torch.from_numpy(mask).float().to(DEVICE)
    mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

    control_tensor = torch.from_numpy(control).float().to(DEVICE)
    control_tensor = control_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)

    # 6. 编码到潜在空间
    with torch.no_grad():
        encoder_posterior = controlnet_model.encode_first_stage(img_tensor)
        x0_latent = controlnet_model.get_first_stage_encoding(encoder_posterior)

        # 缩放mask到潜在空间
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

    cond = {
        "c_concat": [control_tensor],
        "c_crossattn": [text_embedding]
    }
    un_cond = {
        "c_concat": [control_tensor],
        "c_crossattn": [unconditional_embedding]
    }

    # 8. DDIM采样（硬边界生成，不使用 soft mask）
    seed_everything(seed)

    print(f"  📐 生成模式: 硬边界（生成区），缓冲区={buffer_size}px")

    with torch.no_grad():
        # 使用 Soft Mask 采样器
        samples, _ = soft_mask_sampler.sample(
            S=steps,
            batch_size=1,
            shape=(4, IMAGE_SIZE // 8, IMAGE_SIZE // 8),
            conditioning=cond,
            mask=mask_latent,
            x0=x0_latent,
            unconditional_conditioning=un_cond,
            unconditional_guidance_scale=cfg_scale,
            verbose=False,
            # 不使用 soft mask 在采样过程中
            use_soft_mask=False,
            soft_mask_sigma=30.0,
        )

        # 解码
        x_samples = controlnet_model.decode_first_stage(samples)

    # 9. 转换回图像（原始生成结果）
    raw_result = x_samples.cpu().numpy()[0]
    raw_result = np.transpose(raw_result, (1, 2, 0))
    raw_result = ((raw_result + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    return raw_result, hed_filtered


def apply_postprocess(image, raw_result, mask,
                      buffer_size=10, paste_expand=20, blend_width=15, blur_range=0,
                      boundary_blend_mode="none",
                      use_denoise=False, denoise_strength=10):
    """
    三区域后处理（按工程级 Pipeline）

    生成区：直接使用生成结果
    缓冲区：也使用生成结果（与生成时的 buffer_size 对齐）
    拼接外扩：缓冲区再外扩 paste_expand，也使用生成结果
    融合区：从拼接区域边界向外膨胀，做 alpha blending

    Args:
        image: 原图
        raw_result: 原始生成结果
        mask: 二值mask（1=保留，0=修复）
        buffer_size: 缓冲区大小（与生成时保持一致）
        paste_expand: 拼接外扩（保留区向内收缩，使用生成结果）
        blend_width: 融合区宽度（10-20px推荐）
        blur_range: 边界虚化范围（只在融合区）
        boundary_blend_mode: 边界融合方式 (none, poisson, laplacian)
        use_denoise: 是否去噪
        denoise_strength: 去噪强度

    Returns:
        result: 处理后的结果
        blend_heatmap: 融合区热力图
    """
    from scipy import ndimage

    mask = mask.astype(np.float32)
    blend_heatmap = None

    # Step 4: 构造生成区和缓冲区
    mask_gen = (1.0 - mask)  # 1=修复区域（生成区）
    mask_gen_binary = (mask_gen > 0.5).astype(np.uint8)

    # 构造缓冲区：生成区 + buffer_size 膨胀
    if buffer_size > 0:
        kernel_buffer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (buffer_size * 2 + 1, buffer_size * 2 + 1))
        mask_with_buffer_uint8 = cv2.dilate(mask_gen_binary * 255, kernel_buffer, iterations=1)
    else:
        mask_with_buffer_uint8 = mask_gen_binary * 255
    mask_with_buffer = mask_with_buffer_uint8.astype(np.float32) / 255.0
    mask_with_buffer_binary = (mask_with_buffer > 0.5).astype(np.uint8)

    # 构造拼接区域：缓冲区 + paste_expand 膨胀（保留区向内收缩）
    if paste_expand > 0:
        kernel_paste = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (paste_expand * 2 + 1, paste_expand * 2 + 1))
        mask_paste_uint8 = cv2.dilate(mask_with_buffer_uint8, kernel_paste, iterations=1)
    else:
        mask_paste_uint8 = mask_with_buffer_uint8
    mask_paste_binary = (mask_paste_uint8 > 127).astype(np.uint8)

    # 硬拼接：生成区 + 缓冲区 + 拼接外扩 都使用生成结果
    result = image.copy()
    result[mask_paste_binary == 1] = raw_result[mask_paste_binary == 1]

    # 构造融合区：从拼接区域边界向外膨胀 blend_width
    if blend_width > 0:
        kernel_blend = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (blend_width * 2 + 1, blend_width * 2 + 1))
        mask_with_blend_uint8 = cv2.dilate(mask_paste_uint8, kernel_blend, iterations=1)
        mask_with_blend = mask_with_blend_uint8.astype(np.float32) / 255.0
    else:
        mask_with_blend = mask_paste_uint8.astype(np.float32) / 255.0
        mask_with_blend_uint8 = mask_paste_uint8

    # 融合区：在拼接区域外、blend 区内的部分
    mask_paste = mask_paste_uint8.astype(np.float32) / 255.0
    blend_zone = mask_with_blend - mask_paste
    blend_zone = np.clip(blend_zone, 0, 1)

    # 在融合区内，计算到拼接区域边界的距离
    dist_from_paste = ndimage.distance_transform_edt(1 - mask_paste_binary)

    # Step 5: 只在融合区做非生成融合（alpha blending）
    if blend_width > 0:
        # alpha: 距离拼接区域越近 → alpha 越小（用更多生成结果）
        # 距离拼接区域越远 → alpha 越大（用更多原图）
        alpha = np.clip(dist_from_paste / blend_width, 0, 1)

        # 只在融合区应用
        alpha = alpha * blend_zone

        # 生成热力图
        blend_heatmap_raw = (alpha * 255).astype(np.uint8)
        blend_heatmap = cv2.applyColorMap(blend_heatmap_raw, cv2.COLORMAP_JET)
        blend_heatmap = cv2.cvtColor(blend_heatmap, cv2.COLOR_BGR2RGB)

        # 融合：result = generated * (1-alpha) + original * alpha
        alpha_3ch = np.stack([alpha] * 3, axis=-1)
        result = (result * (1.0 - alpha_3ch) + image * alpha_3ch).astype(np.uint8)

    # 边界虚化（只在融合区）
    if blur_range > 0 and blend_width > 0:
        # 计算融合区内到拼接区域边界的距离
        sigma = blur_range / 3.0

        # 虚化权重：在融合区内，靠近拼接区域边界的地方虚化最强
        blur_weight = np.exp(-(dist_from_paste ** 2) / (2 * sigma ** 2))

        # 只在融合区内应用虚化
        blur_weight = blur_weight * blend_zone

        blur_kernel_size_img = min(blur_range * 2 + 1, 151)
        if blur_kernel_size_img % 2 == 0:
            blur_kernel_size_img += 1
        result_blurred = cv2.GaussianBlur(result, (blur_kernel_size_img, blur_kernel_size_img), 0)

        blur_weight_3ch = np.stack([blur_weight] * 3, axis=-1)
        result = (result_blurred * blur_weight_3ch + result * (1.0 - blur_weight_3ch)).astype(np.uint8)

    # Poisson / Laplacian 融合（生成区+融合区一起处理）
    if boundary_blend_mode != "none":
        # 使用整个区域（生成区+拼接外扩+融合区）的 mask
        full_mask = mask_with_blend_uint8.astype(np.uint8)

        if boundary_blend_mode == "poisson":
            moments = cv2.moments(full_mask)
            if moments["m00"] > 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
                try:
                    # 泊松融合会自然过渡边界，整个区域一起处理
                    result = cv2.seamlessClone(result, image, full_mask, (cx, cy), cv2.NORMAL_CLONE)
                except cv2.error:
                    pass

        elif boundary_blend_mode == "laplacian":
            # 拉普拉斯融合，整个区域一起处理
            result = laplacian_pyramid_blend(image, result, full_mask, levels=4)

    # Step 6: 整图轻度去噪（可选）
    if use_denoise and denoise_strength > 0:
        result = cv2.fastNlMeansDenoisingColored(result, None, denoise_strength, denoise_strength, 7, 21)

    return result, blend_heatmap


def laplacian_pyramid_blend(img1, img2, mask, levels=4):
    """拉普拉斯金字塔融合"""
    h, w = img1.shape[:2]
    new_h = (h // (2 ** levels)) * (2 ** levels)
    new_w = (w // (2 ** levels)) * (2 ** levels)

    if new_h != h or new_w != w:
        img1 = cv2.resize(img1, (new_w, new_h))
        img2 = cv2.resize(img2, (new_w, new_h))
        mask = cv2.resize(mask, (new_w, new_h))

    mask_float = mask.astype(np.float32) / 255.0
    if mask_float.ndim == 2:
        mask_float = np.stack([mask_float] * 3, axis=-1)

    def build_gaussian_pyramid(img, levels):
        pyramid = [img.astype(np.float32)]
        for _ in range(levels):
            img = cv2.pyrDown(img)
            pyramid.append(img.astype(np.float32))
        return pyramid

    def build_laplacian_pyramid(img, levels):
        gaussian = build_gaussian_pyramid(img, levels)
        laplacian = []
        for i in range(levels):
            h, w = gaussian[i].shape[:2]
            expanded = cv2.pyrUp(gaussian[i + 1], dstsize=(w, h))
            lap = gaussian[i] - expanded
            laplacian.append(lap)
        laplacian.append(gaussian[-1])
        return laplacian

    lap1 = build_laplacian_pyramid(img1, levels)
    lap2 = build_laplacian_pyramid(img2, levels)
    mask_pyr = build_gaussian_pyramid(mask_float, levels)

    blended_pyramid = []
    for l1, l2, m in zip(lap1, lap2, mask_pyr):
        blended = l1 * (1.0 - m) + l2 * m
        blended_pyramid.append(blended)

    result = blended_pyramid[-1]
    for i in range(levels - 1, -1, -1):
        h, w = blended_pyramid[i].shape[:2]
        result = cv2.pyrUp(result, dstsize=(w, h))
        result = result + blended_pyramid[i]

    return np.clip(result, 0, 255).astype(np.uint8)


# ==================== Gradio 界面逻辑 ====================
class AppState:
    def __init__(self):
        self.original_image = None
        self.resized_image = None
        self.current_mask = None
        self.transform_info = None  # 用于坐标转换
        self.detection_results = None  # YOLO检测结果
        self.annotated_image = None  # 标注后的图像
        self.raw_result = None  # 原始生成结果（未经后处理）
        self.hed_map = None  # HED 控制图
        self.last_prompt = "high quality, detailed, natural"  # 保存上次的 prompt
        self.last_cfg = 9.0  # 保存上次的 CFG
        self.last_buffer_size = 10  # 保存上次的缓冲区大小
        self.last_gen_expand = 3  # 保存上次的生成区外扩
        self.last_mask_for_inpaint = None  # 保存外扩后的 mask


app_state = AppState()


def process_upload(image):
    """处理上传的图像"""
    if image is None:
        return None, None, "请先上传图像"

    # 调整大小
    resized, transform_info = resize_image_keep_aspect(image, IMAGE_SIZE)

    # 保存状态
    app_state.original_image = image
    app_state.resized_image = resized
    app_state.transform_info = transform_info
    app_state.current_mask = None
    app_state.detection_results = None
    app_state.annotated_image = None

    return resized, None, "✅ 图像已上传！请设置置信度阈值并点击'检测物体'按钮"


def process_detect(conf_threshold):
    """处理物体检测"""
    if app_state.resized_image is None:
        return app_state.resized_image, None, "请先上传图像"

    # 检测所有物体
    detection_results, annotated_img, object_choices, info = detect_all_objects(
        app_state.resized_image, conf_threshold
    )

    if detection_results is None:
        return app_state.resized_image, None, info

    # 保存检测结果
    app_state.detection_results = detection_results
    app_state.annotated_image = annotated_img
    app_state.current_mask = None

    return annotated_img, None, info


def process_click(evt: gr.SelectData):
    """处理点击事件 - 根据点击位置选择物体"""
    if app_state.resized_image is None:
        return app_state.resized_image, None, "请先上传图像"

    if app_state.detection_results is None:
        return app_state.resized_image, None, "请先点击'检测物体'按钮"

    # 获取点击坐标
    x, y = int(evt.index[0]), int(evt.index[1])

    # 在检测结果中找到点击位置对应的物体
    masks = app_state.detection_results['masks']
    classes = app_state.detection_results['classes']
    confs = app_state.detection_results['confs']

    clicked_mask = None
    clicked_idx = -1

    for i, mask in enumerate(masks):
        if mask[y, x] > 0.5:  # 点击位置在mask内
            clicked_mask = mask
            clicked_idx = i
            break

    if clicked_mask is None:
        return app_state.annotated_image, None, f"点击位置 ({x}, {y}) 没有检测到物体，请点击绿框内的物体"

    # 二值化mask
    binary_mask = (clicked_mask > 0.5).astype(np.uint8)

    # 保存mask
    app_state.current_mask = binary_mask

    # 创建可视化（红色半透明mask）
    vis_img = app_state.resized_image.copy()
    mask_colored = np.zeros_like(vis_img)
    mask_colored[:, :, 0] = 255  # 红色
    mask_3ch = np.stack([binary_mask, binary_mask, binary_mask], axis=-1)
    vis_img = cv2.addWeighted(vis_img, 0.7, mask_colored * mask_3ch, 0.3, 0)

    # 获取物体信息
    class_name = yolo_model.names[int(classes[clicked_idx])]
    confidence = confs[clicked_idx]

    info = f"✅ 已选择: {class_name} (置信度: {confidence:.2f})\n\n点击'开始修复'按钮进行图像补全"

    return vis_img, None, info


def process_inpaint(prompt, steps, cfg_scale, seed, gen_expand, buffer_size, two_stage,
                    use_custom_hed, custom_hed_image):
    """处理图像修复（三区域 Pipeline）"""
    if app_state.resized_image is None:
        return None, None, None, "请先上传图像"

    if app_state.current_mask is None:
        return None, None, None, "请先点击物体以生成mask"

    # 反转mask（YOLO: 1=物体，ControlNet: 1=保留，0=修复）
    mask_for_inpaint = 1 - app_state.current_mask

    # 生成区外扩（在原始 mask 基础上扩大生成区域）
    gen_expand = float(gen_expand)
    if gen_expand > 0:
        kernel_size = max(1, round(gen_expand * 2 + 1))  # 确保核大小至少为1
        if kernel_size % 2 == 0:
            kernel_size += 1  # 确保是奇数
        mask_gen_uint8 = ((1 - mask_for_inpaint) * 255).astype(np.uint8)  # 1=修复区域
        kernel_expand = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask_gen_expanded = cv2.dilate(mask_gen_uint8, kernel_expand, iterations=1)
        mask_for_inpaint = 1 - (mask_gen_expanded.astype(np.float32) / 255.0)  # 转回 1=保留，0=修复
        print(f"  🔄 生成区外扩: {gen_expand}px (核大小: {kernel_size})")

    # 处理自定义 HED 图
    custom_hed = None
    if use_custom_hed and custom_hed_image is not None:
        custom_hed = custom_hed_image
        print("✨ 使用用户上传的自定义 HED 图")

    # 开始修复（硬边界生成）
    start_time = time.time()
    raw_result, control_map = inpaint_with_controlnet(
        app_state.resized_image,
        mask_for_inpaint,
        prompt=prompt,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        buffer_size=buffer_size,  # 缓冲区大小
        two_stage=two_stage,
        custom_hed=custom_hed,
    )
    elapsed = time.time() - start_time

    # 保存原始结果和参数
    app_state.raw_result = raw_result
    app_state.hed_map = control_map
    app_state.last_prompt = prompt  # 保存 prompt 供二次精炼使用
    app_state.last_cfg = cfg_scale  # 保存 CFG 供二次精炼使用
    app_state.last_buffer_size = buffer_size  # 保存缓冲区大小供后处理使用
    app_state.last_gen_expand = gen_expand  # 保存生成区外扩
    app_state.last_mask_for_inpaint = mask_for_inpaint  # 保存外扩后的 mask

    # 自动应用默认后处理（融合区）
    result, blend_heatmap = apply_postprocess(
        app_state.resized_image,
        raw_result,
        mask_for_inpaint,
        buffer_size=buffer_size,  # 与生成时一致
        paste_expand=20,  # 默认拼接外扩
        blend_width=15,  # 默认融合区宽度
        blur_range=0,
        boundary_blend_mode="none",
        use_denoise=False,
        denoise_strength=10,
    )

    mode_text = "两阶段补全" if two_stage else "单阶段"
    hed_source = "自定义HED" if (use_custom_hed and custom_hed_image is not None) else "自动提取"

    gen_expand_text = f"生成区外扩: {gen_expand}px\n" if gen_expand > 0 else ""
    info = f"✅ 生成完成！\n耗时: {elapsed:.2f} 秒\n模式: {mode_text}\nHED来源: {hed_source}\n步数: {steps}\nCFG: {cfg_scale}\n种子: {seed}\n{gen_expand_text}缓冲区: {buffer_size}px"
    info += f"\n\n📐 Pipeline:\n  生成区→缓冲区→拼接外扩→融合区\n💡 可调整右侧参数后点击'应用后处理'"

    return result, control_map, blend_heatmap, info


def process_postprocess(paste_expand, blend_width, blur_range,
                        boundary_blend_mode, use_denoise, denoise_strength):
    """应用后处理（三区域融合）"""
    if app_state.raw_result is None:
        return None, None, "请先点击'开始生成'生成图像"

    if app_state.last_mask_for_inpaint is None:
        return None, None, "请先点击'开始生成'生成图像"

    # 使用生成时保存的 mask（已包含生成区外扩）
    mask_for_inpaint = app_state.last_mask_for_inpaint

    result, blend_heatmap = apply_postprocess(
        app_state.resized_image,
        app_state.raw_result,
        mask_for_inpaint,
        buffer_size=app_state.last_buffer_size,  # 使用生成时的缓冲区大小
        paste_expand=int(paste_expand),
        blend_width=int(blend_width),
        blur_range=blur_range,
        boundary_blend_mode=boundary_blend_mode,
        use_denoise=use_denoise,
        denoise_strength=int(denoise_strength),
    )

    blend_text = {"none": "无", "poisson": "泊松", "laplacian": "拉普拉斯"}[boundary_blend_mode]

    gen_expand_text = f"生成区外扩: {app_state.last_gen_expand}px\n" if app_state.last_gen_expand > 0 else ""
    info = f"✅ 后处理完成！\n\n{gen_expand_text}缓冲区: {app_state.last_buffer_size}px\n拼接外扩: {int(paste_expand)}px\n融合区宽度: {int(blend_width)}px\n虚化: {blur_range}\n边界融合: {blend_text}\n去噪: {'启用' if use_denoise else '禁用'}"

    return result, blend_heatmap, info


def preview_refined_hed(refine_hed_blur, refine_hed_threshold):
    """预览精炼后的 HED 图"""
    if app_state.raw_result is None:
        return None

    # 从生成结果提取 HED
    hed = extract_hed(app_state.raw_result)

    # 应用模糊
    if refine_hed_blur > 0:
        blur_size = refine_hed_blur * 2 + 1
        hed = cv2.GaussianBlur(hed, (blur_size, blur_size), 0)

    # 应用阈值
    if refine_hed_threshold > 0:
        _, hed = cv2.threshold(hed, refine_hed_threshold, 255, cv2.THRESH_BINARY)

    # 转为 RGB 显示
    if hed.ndim == 2:
        hed = np.stack([hed] * 3, axis=-1)

    return hed


def process_refine(refine_hed_blur, refine_hed_threshold, refine_steps, refine_seed,
                   refine_buffer, refine_expand,
                   paste_expand, blend_width, blur_range,
                   boundary_blend_mode, use_denoise, denoise_strength):
    """二次 HED 精炼 - 在第一次生成结果的基础上精炼"""
    if app_state.raw_result is None:
        return None, None, None, "请先点击'开始生成'生成图像"

    if app_state.current_mask is None:
        return None, None, None, "请先选择要擦除的物体"

    # 获取第一次生成后的混合结果作为基础图像
    mask_for_inpaint = 1 - app_state.current_mask
    first_result, _ = apply_postprocess(
        app_state.resized_image,
        app_state.raw_result,
        mask_for_inpaint,
        buffer_size=app_state.last_buffer_size,  # 使用第一次的缓冲区
        paste_expand=20,  # 默认拼接外扩
        blend_width=15,
        blur_range=0,
        boundary_blend_mode="none",
        use_denoise=False,
        denoise_strength=10,
    )

    # 二次精炼时外扩 mask（生成区）
    refine_expand = int(refine_expand)
    if refine_expand > 0:
        mask_A_uint8 = ((1 - mask_for_inpaint) * 255).astype(np.uint8)  # 1=修复区域
        kernel_expand = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (refine_expand * 2 + 1, refine_expand * 2 + 1))
        mask_A_expanded = cv2.dilate(mask_A_uint8, kernel_expand, iterations=1)
        mask_for_refine = 1 - (mask_A_expanded.astype(np.float32) / 255.0)  # 转回 1=保留，0=修复
        print(f"  🔄 二次精炼: mask外扩 {refine_expand}px")
    else:
        mask_for_refine = mask_for_inpaint

    # 从第一次生成结果提取 HED
    refined_hed = extract_hed(first_result)

    # 应用模糊
    if refine_hed_blur > 0:
        blur_size = refine_hed_blur * 2 + 1
        refined_hed = cv2.GaussianBlur(refined_hed, (blur_size, blur_size), 0)

    # 应用阈值
    if refine_hed_threshold > 0:
        _, refined_hed = cv2.threshold(refined_hed, refine_hed_threshold, 255, cv2.THRESH_BINARY)

    # 在第一次生成结果的基础上进行二次生成（使用外扩后的 mask）
    # 使用第一次生成时的 prompt 和 CFG
    start_time = time.time()
    raw_result, control_map = inpaint_with_controlnet(
        first_result,
        mask_for_refine,  # 使用外扩后的 mask
        prompt=app_state.last_prompt,  # 使用第一次的 prompt
        steps=refine_steps,
        cfg_scale=app_state.last_cfg,  # 使用第一次的 CFG
        seed=refine_seed,
        buffer_size=int(refine_buffer),
        two_stage=False,
        custom_hed=refined_hed,
    )
    elapsed = time.time() - start_time
    print(f"  📝 二次精炼使用: prompt='{app_state.last_prompt}', cfg={app_state.last_cfg}")

    # 更新状态
    app_state.raw_result = raw_result
    app_state.hed_map = control_map

    # 应用后处理（使用外扩后的 mask 和精炼缓冲区）
    result, blend_heatmap = apply_postprocess(
        first_result,
        raw_result,
        mask_for_refine,  # 使用外扩后的 mask
        buffer_size=int(refine_buffer),  # 使用精炼时的缓冲区
        paste_expand=int(paste_expand),
        blend_width=int(blend_width),
        blur_range=blur_range,
        boundary_blend_mode=boundary_blend_mode,
        use_denoise=use_denoise,
        denoise_strength=int(denoise_strength),
    )

    expand_text = f"生成区外扩: {refine_expand}px\n" if refine_expand > 0 else ""
    info = f"✅ 二次精炼完成！\n耗时: {elapsed:.2f} 秒\n{expand_text}缓冲区: {int(refine_buffer)}px\nHED模糊: {refine_hed_blur}\nHED阈值: {refine_hed_threshold}\n步数: {refine_steps}\n种子: {refine_seed}"
    info += f"\n\n📝 使用第一次参数:\n  Prompt: {app_state.last_prompt[:30]}...\n  CFG: {app_state.last_cfg}"

    return result, control_map, blend_heatmap, info


def reset_state():
    """重置状态"""
    app_state.original_image = None
    app_state.resized_image = None
    app_state.current_mask = None
    app_state.transform_info = None
    app_state.detection_results = None
    app_state.annotated_image = None
    app_state.raw_result = None
    app_state.hed_map = None
    app_state.last_prompt = "high quality, detailed, natural"
    app_state.last_cfg = 9.0
    app_state.last_buffer_size = 10
    app_state.last_gen_expand = 3
    app_state.last_mask_for_inpaint = None

    # 返回: input_image, click_image, output_image, soft_mask_image, refine_hed_preview, status_text
    return None, None, None, None, None, "已重置，请上传新图像"


# ==================== 创建 Gradio 界面 ====================
with gr.Blocks(title="ControlNet 物体擦除与修复") as demo:
    gr.Markdown("""
    # 🎨 ControlNet 物体擦除与图像补全
    
    **功能：**
    1. 上传图像
    2. 设置检测颗粒度（置信度阈值）并检测物体
    3. 点击要擦除的物体（点击绿框内的物体）
    4. 自动使用ControlNet HED进行图像补全
    
    **模型：** YOLO11-seg + ControlNet-HED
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
                label="检测颗粒度（置信度阈值）",
                minimum=0.1,
                maximum=0.9,
                value=0.25,
                step=0.05,
                info="越低检测越多物体，越高检测越精确"
            )
            detect_btn = gr.Button("🔍 检测物体", variant="primary", size="lg")

            gr.Markdown("### 3️⃣ 点击要擦除的物体")
            click_image = gr.Image(
                label="点击绿框内的物体",
                type="numpy",
                interactive=True
            )

            gr.Markdown("### 4️⃣ 修复参数")
            prompt = gr.Textbox(
                label="文本提示（可选）",
                value="high quality, detailed, natural",
                placeholder="描述修复后的期望效果"
            )

            with gr.Row():
                steps = gr.Slider(
                    label="采样步数",
                    minimum=20,
                    maximum=100,
                    value=50,
                    step=1
                )
                cfg_scale = gr.Slider(
                    label="CFG Scale",
                    minimum=1.0,
                    maximum=20.0,
                    value=9.0,
                    step=0.5
                )

            seed = gr.Number(
                label="随机种子",
                value=42,
                precision=0
            )

            gr.Markdown("### 5️⃣ 生成参数（三区域 Pipeline）")
            with gr.Row():
                gen_expand = gr.Slider(
                    label="生成区外扩",
                    minimum=0,
                    maximum=100,
                    value=3,
                    step=0.5,
                    info="在原始 mask 基础上扩大生成区域（0=不外扩）"
                )
                buffer_size = gr.Slider(
                    label="缓冲区大小（结构保护）",
                    minimum=0,
                    maximum=80,
                    value=10,
                    step=2,
                    info="HED边缘删除范围（5-10px推荐）"
                )
            with gr.Row():
                two_stage = gr.Checkbox(
                    label="两阶段补全",
                    value=False,
                    info="先补全HED图，再用完整HED引导原图"
                )

            gr.Markdown("### 6️⃣ 自定义 HED 控制图（可选）")
            use_custom_hed = gr.Checkbox(
                label="使用自定义 HED 图",
                value=False,
                info="如果不喜欢自动生成的 HED，可以上传自己的边缘图"
            )
            custom_hed_upload = gr.Image(
                label="上传自定义 HED 图",
                type="numpy",
                interactive=True,
                visible=False
            )

            gr.Markdown("""
            **💡 提示**：
            - 启用后，将**完整使用**您上传的 HED 图（不会被 mask 过滤）
            - HED 图应该是灰度边缘图（黑底白边）
            - 图片尺寸会自动调整以匹配原图
            - 可以用任何边缘检测工具（Canny、HED、XDoG等）生成
            - 如果想要只在保留区域使用边缘，请在上传前自己用 mask 处理
            """)

            inpaint_btn = gr.Button("🚀 开始生成", variant="primary", size="lg")
            reset_btn = gr.Button("🔄 重置", variant="secondary")

        with gr.Column(scale=1):
            gr.Markdown("### 📊 生成结果")
            output_image = gr.Image(
                label="生成/处理结果",
                type="numpy"
            )

            control_image = gr.Image(
                label="HED控制图",
                type="numpy"
            )

            status_text = gr.Textbox(
                label="状态",
                value="请上传图像开始",
                lines=5
            )

            gr.Markdown("---")
            gr.Markdown("### 🎨 后处理（三区域融合）")
            gr.Markdown("*生成区 → 缓冲区 → 拼接外扩 → 融合区*")

            gr.Markdown("#### 拼接外扩（保留区收缩）")
            paste_expand = gr.Slider(
                label="拼接外扩",
                minimum=0,
                maximum=80,
                value=20,
                step=2,
                info="保留区向内收缩，使用生成结果（减少边界痕迹）"
            )

            gr.Markdown("#### 融合区宽度")
            blend_width = gr.Slider(
                label="融合区宽度",
                minimum=0,
                maximum=80,
                value=15,
                step=2,
                info="只在融合区做alpha blending（10-20px推荐）"
            )

            gr.Markdown("#### 边界虚化（可选）")
            blur_range = gr.Slider(
                label="虚化范围",
                minimum=0,
                maximum=150,
                value=0,
                step=5,
                info="高斯衰减：边界极强，两侧急剧减弱（0=不虚化）"
            )

            gr.Markdown("#### 边界融合方式")
            boundary_blend_mode = gr.Radio(
                label="边界融合",
                choices=["none", "poisson", "laplacian"],
                value="none",
                info="none=无 | poisson=泊松融合 | laplacian=拉普拉斯金字塔"
            )

            gr.Markdown("#### 去噪")
            use_denoise = gr.Checkbox(
                label="启用去噪",
                value=False,
                info="对结果应用非局部均值去噪"
            )
            denoise_strength = gr.Slider(
                label="去噪强度",
                minimum=1,
                maximum=30,
                value=10,
                step=1,
                info="越大去噪越强"
            )

            postprocess_btn = gr.Button("✨ 应用后处理", variant="secondary", size="lg")

            gr.Markdown("---")
            gr.Markdown("### 🔄 二次 HED 精炼")
            gr.Markdown("*从生成结果提取 HED，调整后用于二次生成*")

            with gr.Row():
                refine_hed_blur = gr.Slider(
                    label="HED 模糊",
                    minimum=0,
                    maximum=20,
                    value=0,
                    step=1,
                    info="对提取的 HED 应用模糊"
                )
                refine_hed_threshold = gr.Slider(
                    label="HED 阈值",
                    minimum=0,
                    maximum=255,
                    value=0,
                    step=5,
                    info="二值化阈值，0=不应用"
                )

            with gr.Row():
                refine_steps = gr.Slider(
                    label="精炼步数",
                    minimum=20,
                    maximum=100,
                    value=50,
                    step=5
                )
                refine_seed = gr.Number(
                    label="精炼种子",
                    value=42,
                    precision=0
                )

            refine_buffer = gr.Slider(
                label="精炼缓冲区",
                minimum=0,
                maximum=80,
                value=10,
                step=2,
                info="二次精炼时的缓冲区大小（5-10px推荐，大物体可调大）"
            )

            refine_expand = gr.Slider(
                label="生成区外扩",
                minimum=0,
                maximum=100,
                value=0,
                step=2,
                info="二次精炼时扩大生成区域（0=不外扩）"
            )

            refine_hed_preview = gr.Image(
                label="精炼 HED 预览",
                type="numpy"
            )

            refine_btn = gr.Button("🔄 二次精炼", variant="secondary", size="lg")

            gr.Markdown("### 🎯 Soft Mask 热力图")
            soft_mask_image = gr.Image(
                label="Soft Mask 热力图",
                type="numpy"
            )

    # ==================== 事件绑定 ====================
    # 上传图像
    input_image.upload(
        fn=process_upload,
        inputs=[input_image],
        outputs=[click_image, output_image, status_text]
    )

    # 检测物体
    detect_btn.click(
        fn=process_detect,
        inputs=[conf_threshold],
        outputs=[click_image, output_image, status_text]
    )

    # 点击选择物体
    click_image.select(
        fn=process_click,
        inputs=None,
        outputs=[click_image, output_image, status_text]
    )

    # 切换自定义 HED 选项
    use_custom_hed.change(
        fn=lambda x: gr.update(visible=x),
        inputs=[use_custom_hed],
        outputs=[custom_hed_upload]
    )

    # 开始生成
    inpaint_btn.click(
        fn=process_inpaint,
        inputs=[prompt, steps, cfg_scale, seed, gen_expand, buffer_size, two_stage,
                use_custom_hed, custom_hed_upload],
        outputs=[output_image, control_image, soft_mask_image, status_text]
    )

    # 应用后处理
    postprocess_btn.click(
        fn=process_postprocess,
        inputs=[paste_expand, blend_width, blur_range,
                boundary_blend_mode, use_denoise, denoise_strength],
        outputs=[output_image, soft_mask_image, status_text]
    )

    # 二次 HED 精炼预览
    refine_hed_blur.change(
        fn=preview_refined_hed,
        inputs=[refine_hed_blur, refine_hed_threshold],
        outputs=[refine_hed_preview]
    )
    refine_hed_threshold.change(
        fn=preview_refined_hed,
        inputs=[refine_hed_blur, refine_hed_threshold],
        outputs=[refine_hed_preview]
    )

    # 二次精炼
    refine_btn.click(
        fn=process_refine,
        inputs=[refine_hed_blur, refine_hed_threshold, refine_steps, refine_seed,
                refine_buffer, refine_expand,
                paste_expand, blend_width, blur_range,
                boundary_blend_mode, use_denoise, denoise_strength],
        outputs=[output_image, control_image, soft_mask_image, status_text]
    )

    # 重置
    reset_btn.click(
        fn=reset_state,
        inputs=[],
        outputs=[input_image, click_image, output_image, soft_mask_image, refine_hed_preview, status_text]
    )

    gr.Markdown("""
    ---
    ## 📐 四区域 Pipeline（工程级）
    
    ```
    生成区：原始mask，只在这里生成（硬边界）
    缓冲区：生成区外扩 5-10px，HED边缘也删除（结构保护）
    拼接外扩：缓冲区再外扩 20px，也使用生成结果（减少边界痕迹）
    融合区：拼接区域外扩 10-20px，只做alpha blending（软边界融合）
    ```
    
    ### 🎯 参数说明
    
    | 参数 | 说明 | 推荐值 |
    |------|------|--------|
    | **缓冲区大小** | 结构保护区，HED也会删除 | 5-10px |
    | **拼接外扩** | 保留区收缩，使用生成结果 | 10-30px |
    | **融合区宽度** | 只在融合区做融合，不影响生成 | 10-20px |
    | **虚化范围** | 边界虚化（可选） | 0-30 |
    | **去噪强度** | 整图轻度去噪 | 5-10 |
    
    ### ✅ 为什么这样设计
    
    - **生成区只生成**：避免扩散模型在边界自激
    - **缓冲区删HED**：确保没有被删物体的边缘残留
    - **拼接外扩**：保留区内的原图可能有残留痕迹，用生成结果覆盖
    - **融合区只融合**：非生成式边界处理，效果稳定
    
    ### 💡 优势
    
    - **硬边界生成 + 软边界融合**：这是 AI 橡皮擦的核心原理
    - **生成与后处理分离**：可独立调整融合参数
    - **迭代优化**：二次精炼进一步提升质量
    
    **支持的物体类别：** YOLO COCO 80类（人、车、动物、家具、电子产品等）
    """)

# ==================== 启动 ====================
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False
    )
