"""
Gradio 交互式物体擦除和图像补全界面（简化版）

================================================================================
整体架构说明
================================================================================

本系统采用 **YOLO + ControlNet HED** 的组合方案实现物体擦除：

1. YOLO11-seg：实例分割模型，用于检测和分割图像中的物体，生成精确的物体mask
2. ControlNet HED：基于边缘引导的图像补全模型，利用HED边缘图作为结构约束

================================================================================
核心算法流程
================================================================================

Step 1: 物体检测与分割
    - 使用 YOLO11-seg 检测图像中所有物体
    - 用户点击选择要擦除的物体，获取对应的分割mask

Step 2: HED边缘提取与过滤
    - 对原图提取 HED (Holistically-Nested Edge Detection) 边缘图
    - 【关键】删除生成区和缓冲区内的边缘，避免被删物体的边缘残留干扰生成

Step 3: 扩散模型补全
    - 将过滤后的HED图作为ControlNet的控制信号
    - 使用 DDIM 采样器进行条件生成，只在mask区域生成新内容
    - 可选：启用空间变化噪音，使边界过渡更平滑

================================================================================
三区域设计（重要）
================================================================================

为了获得高质量的补全效果，我们将图像分为三个区域：

┌─────────────────────────────────────────┐
│                                         │
│           保留区（原图不变）              │
│                                         │
│    ┌─────────────────────────────┐      │
│    │      缓冲区（HED删除）        │      │
│    │                             │      │
│    │    ┌─────────────────┐      │      │
│    │    │                 │      │      │
│    │    │    生成区        │      │      │
│    │    │   （补全区域）    │      │      │
│    │    │                 │      │      │
│    │    └─────────────────┘      │      │
│    │                             │      │
│    └─────────────────────────────┘      │
│                                         │
└─────────────────────────────────────────┘

- 生成区：原始mask区域，扩散模型只在这里生成新内容
- 缓冲区：生成区向外膨胀的区域，删除此区域的HED边缘（防止被删物体边缘残留）
- 保留区：完全保留原图和原始HED边缘

================================================================================
依赖安装
================================================================================
pip install gradio ultralytics opencv-python torch numpy pillow pytorch-lightning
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
from soft_mask_utils import SoftMaskSampler, SpatialVaryingDenoiseSampler, create_soft_mask_from_binary  # 空间变化噪音采样器
from pytorch_lightning import seed_everything  # 随机种子设置
import time                                    # 计时


# ==================== 全局配置 ====================
MODEL_CONFIG = './models/cldm_v15.yaml'    # ControlNet模型配置文件
MODEL_WEIGHT = './models/control_sd15_hed.pth'  # ControlNet HED权重
YOLO_MODEL = 'yolo11n-seg.pt'              # YOLO分割模型
IMAGE_SIZE = 512                            # 统一图像尺寸（SD1.5原生分辨率）
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'  # 计算设备


# ==================== 模型加载 ====================
# 注意：模型在启动时加载到内存，避免每次推理重复加载
print("正在加载模型...")

# --------------- ControlNet HED 模型 ---------------
# ControlNet 是在 Stable Diffusion 基础上增加的控制分支
# HED版本使用边缘图作为控制信号，引导图像生成
print("  加载 ControlNet HED 模型...")
controlnet_model = create_model(MODEL_CONFIG).cpu()  # 先在CPU创建模型结构
controlnet_model.load_state_dict(load_state_dict(MODEL_WEIGHT, location=DEVICE))  # 加载权重
controlnet_model = controlnet_model.to(DEVICE)  # 移动到GPU

# DDIM采样器：确定性采样，支持mask-based inpainting
ddim_sampler = DDIMSampler(controlnet_model)

# Soft Mask采样器：包装DDIM，支持空间变化噪音（边界处噪音强度平滑过渡）
soft_mask_sampler = SoftMaskSampler(ddim_sampler)

# 空间变化去噪采样器：加噪+去噪都支持空间变化
spatial_denoise_sampler = SpatialVaryingDenoiseSampler(ddim_sampler)
print("  ✅ ControlNet 加载完成")

# --------------- YOLO 分割模型 ---------------
# YOLOv11-seg：实时实例分割，输出每个物体的mask
print("  加载 YOLO 分割模型...")
yolo_model = YOLO(YOLO_MODEL)
print("  ✅ YOLO 加载完成")

# --------------- HED 边缘检测器 ---------------
# HED (Holistically-Nested Edge Detection)：深度学习边缘检测
# 输出软边缘图（0-255灰度），比Canny更平滑、更语义化
print("  加载 HED 检测器...")
hed_detector = HEDDetector()
print("  ✅ HED 加载完成")

print("✅ 所有模型加载完成！\n")


# ==================== 工具函数 ====================

def extract_hed(img_uint8):
    """
    提取图像的 HED 软边缘

    HED (Holistically-Nested Edge Detection) 是一种深度学习边缘检测方法，
    相比传统Canny边缘，HED输出的边缘更加平滑、语义化，适合作为图像生成的控制信号。

    Args:
        img_uint8: numpy数组 (H, W, 3)，uint8类型，RGB格式

    Returns:
        hed_map: numpy数组 (H, W)，uint8类型，0-255灰度边缘图
                 - 0 = 无边缘（黑色）
                 - 255 = 强边缘（白色）
    """
    return hed_detector(img_uint8)


def resize_image_keep_aspect(img, target_size=512):
    """
    保持宽高比缩放图像，并填充到正方形

    Stable Diffusion 1.5 原生训练分辨率是 512x512，
    为了获得最佳效果，我们将图像缩放到这个尺寸。

    Args:
        img: numpy数组 (H, W, 3)，输入图像
        target_size: 目标正方形边长，默认512

    Returns:
        canvas: numpy数组 (target_size, target_size, 3)，缩放后的正方形图像
        transform_info: 元组 (x_offset, y_offset, new_w, new_h)，用于坐标转换
    """
    h, w = img.shape[:2]

    # 计算缩放比例（以长边为基准）
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)

    # 使用 Lanczos 插值（高质量缩放）
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    # 创建白色正方形画布，将图像居中放置
    canvas = np.ones((target_size, target_size, 3), dtype=np.uint8) * 255
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = img_resized

    return canvas, (x_offset, y_offset, new_w, new_h)


def detect_all_objects(image, conf_threshold=0.25):
    """
    使用YOLO检测图像中的所有物体

    YOLOv11-seg 是实时实例分割模型，可以同时输出：
    - 边界框 (bounding box)
    - 分割掩码 (segmentation mask)
    - 类别和置信度

    Args:
        image: numpy数组 (H, W, 3)，输入图像
        conf_threshold: 置信度阈值，低于此值的检测结果会被过滤
                       - 较低值（如0.1）：检测更多物体，但可能有误检
                       - 较高值（如0.5）：检测更精确，但可能漏检

    Returns:
        detection_results: 字典，包含所有检测结果
            - 'masks': list of numpy arrays，每个物体的分割mask
            - 'boxes': numpy array (N, 4)，边界框坐标 [x1, y1, x2, y2]
            - 'classes': numpy array (N,)，类别索引
            - 'confs': numpy array (N,)，置信度
        annotated_img: numpy数组，绘制了边界框的图像（用于可视化）
        object_choices: list of str，物体描述列表（用于UI显示）
        info: str，状态信息
    """
    h, w = image.shape[:2]

    # YOLO推理
    results = yolo_model(image, conf=conf_threshold, verbose=False)

    # 检查是否有检测结果
    if len(results) == 0 or results[0].masks is None:
        return None, image, [], "未检测到任何物体，请降低置信度阈值"

    # 提取检测结果
    masks = results[0].masks.data.cpu().numpy()    # 分割mask (N, H', W')
    boxes = results[0].boxes.xyxy.cpu().numpy()    # 边界框 (N, 4)
    classes = results[0].boxes.cls.cpu().numpy()   # 类别 (N,)
    confs = results[0].boxes.conf.cpu().numpy()    # 置信度 (N,)

    # 将mask调整到原图尺寸（YOLO输出的mask可能是下采样的）
    # 【正确做法】先用双线性插值放大（保持边缘细节），然后在使用时二值化
    masks_resized = []
    for mask in masks:
        # 用 INTER_LINEAR 插值放大，保持边缘精度
        mask_resized = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        # 二值化（> 0.5），避免边缘模糊值
        mask_resized = (mask_resized > 0.5).astype(np.float32)
        masks_resized.append(mask_resized)

    detection_results = {
        'masks': masks_resized,
        'boxes': boxes,
        'classes': classes,
        'confs': confs
    }

    # 绘制标注图像（用于用户交互）
    annotated_img = image.copy()
    object_choices = []

    for i, (box, cls, conf) in enumerate(zip(boxes, classes, confs)):
        class_name = yolo_model.names[int(cls)]  # 获取类别名称
        x1, y1, x2, y2 = box.astype(int)

        # 绘制绿色边界框
        color = (0, 255, 0)
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)

        # 绘制标签
        label = f"{i+1}. {class_name} {conf:.2f}"
        cv2.putText(annotated_img, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        object_choices.append(f"{i+1}. {class_name} (置信度: {conf:.2f})")

    info = f"✅ 检测到 {len(object_choices)} 个物体！请点击绿框内的物体"

    return detection_results, annotated_img, object_choices, info


def inpaint_with_controlnet(image, mask, prompt="high quality, detailed",
                            steps=50, cfg_scale=9.0, seed=42,
                            buffer_size=10, hed_feather=0,
                            use_spatial_varying=False, strength_sigma=30.0,
                            primary_mask=None, auxiliary_masks=None,
                            custom_hed=None):
    """
    使用 ControlNet HED 进行图像修复/补全

    ================================================================================
    算法原理详解
    ================================================================================

    本函数实现了基于边缘引导的扩散模型图像补全，核心思想是：

    1. 【边缘引导】利用保留区域的HED边缘作为结构约束，引导生成区域的内容
       与周围环境在结构上保持一致

    2. 【缓冲区设计】在生成区域周围设置缓冲区，删除缓冲区内的HED边缘，
       避免被删除物体的边缘残留干扰生成结果

    3. 【潜在空间补全】在VAE的潜在空间（latent space）进行补全：
       - 保留区域：使用原图编码后的潜在表示
       - 生成区域：由扩散模型生成新的潜在表示

    ================================================================================
    扩散模型补全流程
    ================================================================================

    1. 编码阶段：
       原图 (512x512x3) → VAE Encoder → 潜在表示 (64x64x4)

    2. 扩散过程：
       - 从纯噪音开始，逐步去噪
       - 每一步：生成区域去噪，保留区域用原图潜在表示替换
       - ControlNet 在每一步注入边缘引导信号

    3. 解码阶段：
       最终潜在表示 (64x64x4) → VAE Decoder → 补全结果 (512x512x3)

    ================================================================================

    Args:
        image: numpy数组 (H, W, 3)，范围 [0, 255]，uint8类型，RGB格式
        mask: numpy数组 (H, W)，float类型
              - 1 = 保留区域（使用原图）
              - 0 = 修复区域（需要生成）
        prompt: str，文本提示，描述期望生成的内容
        steps: int，DDIM采样步数
               - 步数越多，生成质量越高，但速度越慢
               - 推荐值：30-50（质量与速度的平衡）
        cfg_scale: float，Classifier-Free Guidance 强度
                   - 控制生成结果与文本提示的相关性
                   - 较低值（1-5）：更随机、多样
                   - 较高值（7-15）：更贴合提示，但可能过饱和
                   - 推荐值：7-9
        seed: int，随机种子，相同种子生成相同结果
        buffer_size: int，缓冲区大小（像素）
                     - 生成区域向外膨胀的距离
                     - 缓冲区内的HED边缘会被删除
                     - 推荐值：5-10px
        use_spatial_varying: bool，是否启用空间变化强度
                             - True：过渡区使用线性强度加噪和去噪
                             - False：使用硬边界mask
        strength_sigma: float，过渡带宽度（图像像素）
                        - 内部自动转换到潜在空间（÷8）
                        - 推荐值：50-150 像素

        空间变化强度原理：
        - 每个像素有一个 strength ∈ [0, 1]
        - 加噪：x_t = (1-s)*x0_noised + s*x_current
        - 去噪：x_{t-1} = (1-s)*x0 + s*x_denoised
        - strength=0：保持原图，strength=1：完全生成

    Returns:
        result: numpy数组 (H, W, 3)，uint8类型，补全后的图像
        hed_filtered: numpy数组 (H, W)，uint8类型，过滤后的HED边缘图（用于可视化）
        mask_vis: numpy数组 (H, W, 3)，uint8类型，生成区可视化（热力图）
        soft_mask_vis: numpy数组 (H, W, 3)，uint8类型，空间变化噪音可视化（热力图）
    """

    # ==========================================================================
    # Step 1: 图像预处理
    # ==========================================================================

    # 1.1 将图像归一化到 [-1, 1]
    # Stable Diffusion 的 VAE 期望输入范围是 [-1, 1]
    img_normalized = image.astype(np.float32) / 127.5 - 1.0

    # 1.2 预处理修复区域（用于HED提取）
    # 问题：如果直接对有物体的图像提取HED，被删物体的边缘也会被检测到
    # 解决：先用 cv2.inpaint 简单填充修复区域，再提取HED
    img_uint8 = image.copy()
    mask_binary = (mask > 0.5).astype(np.uint8)  # 二值化mask

    if mask_binary.sum() < mask_binary.size:
        # 创建inpaint mask：1=需要填充的区域
        inpaint_mask = (1 - mask_binary) * 255
        # 使用 Telea 算法快速填充（非深度学习方法，仅用于预处理）
        img_for_detection = cv2.inpaint(img_uint8, inpaint_mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    else:
        img_for_detection = img_uint8

    # ==========================================================================
    # Step 2: HED边缘提取与过滤
    # ==========================================================================

    # 2.1 提取HED边缘图（或使用自定义HED）
    use_custom_hed_flag = custom_hed is not None
    if use_custom_hed_flag:
        print("  📤 使用自定义 HED 图（跳过 mask 过滤和膨胀）")
        # 确保自定义 HED 是灰度图
        if len(custom_hed.shape) == 3:
            hed_map = cv2.cvtColor(custom_hed, cv2.COLOR_RGB2GRAY)
        else:
            hed_map = custom_hed.copy()
        # 确保尺寸匹配
        if hed_map.shape[:2] != image.shape[:2]:
            hed_map = cv2.resize(hed_map, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        hed_map = hed_map.astype(np.uint8)
        # 自定义 HED 直接使用，不进行任何过滤
        hed_filtered = hed_map
    else:
        print("  🔍 自动提取 HED 图")
        hed_map = extract_hed(img_for_detection)

    # 2.2 定义三区域
    # mask_gen: 生成区域（1=需要生成，0=保留）
    mask_gen = (1.0 - mask)
    mask_gen_uint8 = (mask_gen * 255).astype(np.uint8)

    # 2.3 构造缓冲区（只针对主物体，辅助物体保留 HED 边缘）
    # 缓冲区的作用：
    # - 删除主物体区域+缓冲区内的HED边缘，避免被删主物体的边缘残留
    # - 辅助物体的 HED 边缘保留，可以帮助引导生成
    # - 即使主物体缓冲区扩展到辅助物体区域，也保留辅助物体的 HED 边缘

    # 确定用于 HED 删除的 mask（主物体）
    if primary_mask is not None:
        # 只对主物体计算缓冲区
        mask_for_hed_delete = primary_mask.astype(np.float32)
        print(f"  🎯 主物体+辅助物体模式: HED删除只针对主物体")
    else:
        # 没有区分主/辅助物体，对整个生成区删除 HED
        mask_for_hed_delete = mask_gen

    mask_for_hed_uint8 = (mask_for_hed_delete * 255).astype(np.uint8)

    if buffer_size > 0:
        # 使用椭圆形结构元素进行膨胀（比矩形更平滑）
        kernel_buffer = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (buffer_size * 2 + 1, buffer_size * 2 + 1)
        )
        mask_buffer_uint8 = cv2.dilate(mask_for_hed_uint8, kernel_buffer, iterations=1)
    else:
        mask_buffer_uint8 = mask_for_hed_uint8

    # 【关键】从缓冲区中排除辅助物体区域，保留辅助物体的 HED 边缘
    if auxiliary_masks is not None and len(auxiliary_masks) > 0:
        # 合并所有辅助物体的 mask
        aux_combined = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
        for aux_mask in auxiliary_masks:
            aux_combined = np.maximum(aux_combined, (aux_mask > 0.5).astype(np.uint8))

        # 从缓冲区中排除辅助物体区域
        # mask_buffer_uint8 中辅助物体区域设为 0（不删除 HED）
        mask_buffer_uint8 = mask_buffer_uint8 * (1 - aux_combined)
        print(f"  ➕ 保护辅助物体 HED: {len(auxiliary_masks)} 个辅助物体区域被排除")

    mask_buffer = mask_buffer_uint8.astype(np.float32) / 255.0

    print(f"  📐 区域统计: 总生成区={mask_gen.sum():.0f}px, HED删除区={mask_buffer.sum():.0f}px, buffer={buffer_size}px")

    # 2.4 过滤HED边缘（支持羽化）
    # 【重要】如果使用自定义 HED，跳过所有过滤处理
    if not use_custom_hed_flag:
        # 只删除主物体+缓冲区内的边缘（辅助物体区域保留边缘）
        if hed_feather > 0:
            # 羽化模式：对缓冲区 mask 进行高斯模糊，让 HED 边缘渐变消失
            feather_kernel = int(hed_feather)
            if feather_kernel % 2 == 0:
                feather_kernel += 1
            feather_kernel = max(3, feather_kernel)

            mask_buffer_feathered = cv2.GaussianBlur(
                (mask_buffer * 255).astype(np.uint8),
                (feather_kernel, feather_kernel), 0
            ).astype(np.float32) / 255.0

            # 用羽化后的 mask 过滤 HED：保留区=1，删除区=0，边界=渐变
            hed_keep_weight = 1.0 - mask_buffer_feathered
            hed_filtered = (hed_map.astype(np.float32) * hed_keep_weight).astype(np.uint8)
            print(f"  🌊 HED 羽化: {feather_kernel}（核大小），边缘渐变过渡")
        else:
            # 硬边界模式
            hed_filtered = hed_map.copy()
            hed_filtered[mask_buffer > 0.5] = 0  # 将主物体缓冲区内的边缘设为0（黑色）

        # 2.5 辅助物体区域 HED 边缘加强
        if auxiliary_masks is not None and len(auxiliary_masks) > 0:
            # 合并所有辅助物体的 mask（如果前面没有创建 aux_combined）
            aux_region = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
            for aux_mask in auxiliary_masks:
                aux_region = np.maximum(aux_region, aux_mask.astype(np.float32))

            # 在辅助物体区域增强 HED 边缘（乘以增强系数，然后 clip）
            hed_boost_factor = 1.5  # 增强系数
            hed_aux_boosted = hed_filtered.astype(np.float32) * hed_boost_factor
            hed_aux_boosted = np.clip(hed_aux_boosted, 0, 255).astype(np.uint8)

            # 只在辅助物体区域应用增强
            aux_mask_bool = aux_region > 0.5
            hed_filtered[aux_mask_bool] = hed_aux_boosted[aux_mask_bool]
            print(f"  💪 辅助物体 HED 加强: {hed_boost_factor}x")

        if primary_mask is not None and auxiliary_masks is not None and len(auxiliary_masks) > 0:
            print(f"  🎨 HED 过滤: 删除主物体+缓冲区边缘，保留+加强辅助物体边缘")
        elif primary_mask is not None:
            print(f"  🎨 HED 过滤: 删除主物体+缓冲区边缘")
        else:
            print(f"  🎨 HED 过滤: 删除生成区+缓冲区边缘")
    else:
        print(f"  🎨 自定义 HED: 直接使用，不进行 mask 过滤和膨胀")

    # 将灰度HED转为3通道（ControlNet期望3通道输入）
    # 并归一化到 [0, 1]
    control = np.stack([hed_filtered] * 3, axis=-1).astype(np.float32) / 255.0

    # ==========================================================================
    # Step 3: 转换为PyTorch张量
    # ==========================================================================

    # 3.1 图像张量
    # numpy (H, W, C) → torch (1, C, H, W)
    img_tensor = torch.from_numpy(img_normalized).float().to(DEVICE)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

    # 3.2 Mask张量
    # numpy (H, W) → torch (1, 1, H, W)
    mask_tensor = torch.from_numpy(mask).float().to(DEVICE)
    mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)

    # 3.3 控制信号张量
    # numpy (H, W, C) → torch (1, C, H, W)
    control_tensor = torch.from_numpy(control).float().to(DEVICE)
    control_tensor = control_tensor.permute(2, 0, 1).unsqueeze(0)

    # ==========================================================================
    # Step 4: 编码到潜在空间 (Latent Space)
    # ==========================================================================
    # VAE将 512x512x3 的图像编码为 64x64x4 的潜在表示
    # 潜在空间的优势：
    # - 计算量大幅减少（空间缩小8倍）
    # - 潜在表示更紧凑，便于扩散模型学习

    with torch.no_grad():
        # 4.1 编码原图到潜在空间
        encoder_posterior = controlnet_model.encode_first_stage(img_tensor)
        x0_latent = controlnet_model.get_first_stage_encoding(encoder_posterior)
        # x0_latent: (1, 4, 64, 64)

        # 4.2 缩放mask到潜在空间
        # 因为潜在空间是原图的 1/8，所以mask也要相应缩放
        mask_latent = torch.nn.functional.interpolate(
            mask_tensor,
            size=(IMAGE_SIZE // 8, IMAGE_SIZE // 8),  # 512/8 = 64
            mode='nearest'  # 使用最近邻插值保持二值性
        )
        # 将单通道mask扩展到4通道（与潜在表示通道数匹配）
        mask_latent = mask_latent.repeat(1, x0_latent.shape[1], 1, 1)
        # mask_latent: (1, 4, 64, 64)

    # ==========================================================================
    # Step 5: 准备条件嵌入 (Conditioning)
    # ==========================================================================
    # Stable Diffusion 使用 CLIP 文本编码器将文本提示转换为嵌入向量

    # 5.1 文本条件嵌入
    text_embedding = controlnet_model.get_learned_conditioning([prompt])

    # 5.2 无条件嵌入（用于 Classifier-Free Guidance）
    unconditional_embedding = controlnet_model.get_learned_conditioning([""])

    # 5.3 设置 ControlNet 控制强度
    # control_scales 控制 ControlNet 在每个解码器块的影响强度
    # [1.0] * 13 表示所有块都使用相同的完全强度
    controlnet_model.control_scales = [1.0] * 13

    # 5.4 构造条件字典
    # c_concat: ControlNet控制信号（HED边缘图）
    # c_crossattn: 文本条件嵌入
    cond = {"c_concat": [control_tensor], "c_crossattn": [text_embedding]}
    un_cond = {"c_concat": [control_tensor], "c_crossattn": [unconditional_embedding]}

    # ==========================================================================
    # Step 6: DDIM 采样（扩散模型核心）
    # ==========================================================================
    # DDIM (Denoising Diffusion Implicit Models) 采样过程：
    # 1. 从纯噪音开始
    # 2. 每一步根据当前噪音预测"干净"图像
    # 3. 根据预测结果计算下一步的噪音
    # 4. 重复直到达到指定步数
    #
    # Inpainting 特殊处理：
    # - 每一步后，用原图潜在表示替换保留区域
    # - 只让生成区域参与去噪过程

    seed_everything(seed)  # 设置随机种子，确保可复现

    # 将图像空间像素转换为潜在空间像素（÷8）
    strength_sigma_latent = strength_sigma / 8.0

    spatial_text = f"启用（σ={strength_sigma}px → 潜在空间{strength_sigma_latent:.1f}）" if use_spatial_varying else "禁用"
    print(f"  📐 生成模式: 缓冲区={buffer_size}px")
    print(f"  🌊🎯 空间变化强度: {spatial_text}")

    with torch.no_grad():
        if use_spatial_varying:
            # 使用空间变化强度采样器：加噪和去噪使用相同的 strength_mask
            samples, _ = spatial_denoise_sampler.sample(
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
                strength_sigma=strength_sigma_latent,  # 使用潜在空间的 sigma
            )
        else:
            # 使用普通 DDIM 采样器（硬边界）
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
        # samples: (1, 4, 64, 64)

        # 解码潜在表示回图像空间
        x_samples = controlnet_model.decode_first_stage(samples)
        # x_samples: (1, 3, 512, 512)

    # ==========================================================================
    # Step 7: 后处理
    # ==========================================================================

    # 7.1 转换为numpy数组
    # torch (1, C, H, W) → numpy (H, W, C)
    result = x_samples.cpu().numpy()[0]
    result = np.transpose(result, (1, 2, 0))

    # 7.2 反归一化到 [0, 255]
    # [-1, 1] → [0, 255]
    result = ((result + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    # ==========================================================================
    # Step 8: 生成可视化图像
    # ==========================================================================

    # 8.1 生成区可视化（热力图）
    # 显示哪些区域是生成区（红色）、缓冲区（黄色）、保留区（蓝色）
    mask_vis = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

    # 保留区：蓝色
    mask_vis[:, :, 2] = 100  # 蓝色背景

    # 缓冲区：黄色（生成区膨胀后 - 生成区）
    buffer_only = (mask_buffer > 0.5) & (mask_gen < 0.5)
    mask_vis[buffer_only, 0] = 255  # R
    mask_vis[buffer_only, 1] = 255  # G
    mask_vis[buffer_only, 2] = 0    # B

    # 生成区：红色
    mask_vis[mask_gen > 0.5, 0] = 255  # R
    mask_vis[mask_gen > 0.5, 1] = 0    # G
    mask_vis[mask_gen > 0.5, 2] = 0    # B

    # 8.2 空间变化强度可视化（strength_mask 热力图）
    if use_spatial_varying:
        # 使用 distance transform 创建 strength mask
        # 与采样器中使用的相同算法
        mask_binary_for_soft = (mask_gen > 0.5).astype(np.uint8)

        # 缩放到潜在空间尺寸（与实际采样时一致）
        mask_latent_size = cv2.resize(mask_binary_for_soft, (IMAGE_SIZE // 8, IMAGE_SIZE // 8),
                                      interpolation=cv2.INTER_NEAREST)

        # 计算 strength mask（使用线性过渡）
        from scipy import ndimage
        # 从保留区（mask=0）向生成区（mask=1）计算距离
        # 先计算保留区到生成区边界的距离
        dist_from_gen = ndimage.distance_transform_edt(1 - mask_latent_size)

        # strength: 0 = 保留原图，1 = 完全生成
        # 使用线性过渡（将图像空间 sigma 转换为潜在空间）
        sigma_latent = strength_sigma / 8.0
        strength_latent = np.clip(dist_from_gen / sigma_latent, 0, 1)
        strength_latent = 1.0 - strength_latent  # 反转：靠近生成区=高，远离=低
        strength_latent[mask_latent_size > 0.5] = 1.0  # 生成区内完全为1

        # 上采样回图像空间用于可视化
        strength_image = cv2.resize(strength_latent, (IMAGE_SIZE, IMAGE_SIZE),
                                    interpolation=cv2.INTER_LINEAR)

        # 转换为热力图（红=高强度/生成，蓝=低强度/保留）
        strength_uint8 = (strength_image * 255).clip(0, 255).astype(np.uint8)
        soft_mask_vis = cv2.applyColorMap(strength_uint8, cv2.COLORMAP_JET)
        soft_mask_vis = cv2.cvtColor(soft_mask_vis, cv2.COLOR_BGR2RGB)
    else:
        # 如果未启用空间变化噪音，显示硬边界 mask
        # 直接显示二值 mask（保留区=蓝色，生成区=红色）
        hard_mask_uint8 = ((1.0 - mask_gen) * 255).clip(0, 255).astype(np.uint8)
        soft_mask_vis = cv2.applyColorMap(hard_mask_uint8, cv2.COLORMAP_JET)
        soft_mask_vis = cv2.cvtColor(soft_mask_vis, cv2.COLOR_BGR2RGB)

    return result, hed_filtered, mask_vis, soft_mask_vis


# ==================== Gradio 界面逻辑 ====================

class AppState:
    """
    应用状态管理类

    用于在多个Gradio回调函数之间共享状态，避免使用全局变量。
    保存了当前处理的图像、mask、检测结果等中间数据。
    """

    def __init__(self):
        self.original_image = None      # 原始上传图像
        self.resized_image = None       # 缩放后的图像 (512x512)
        self.current_mask = None        # 当前合并后的mask（所有选中物体）
        self.primary_object = None      # 主移除物体 (mask, class_name, conf)，HED边缘删除+缓冲区中心
        self.auxiliary_objects = []     # 辅助移除物体列表 [(mask, class_name, conf), ...]，保留HED边缘
        self.transform_info = None      # 坐标转换信息
        self.detection_results = None   # YOLO检测结果
        self.annotated_image = None     # 标注了边界框的图像


# 创建全局状态实例
app_state = AppState()


def process_upload(image):
    """
    处理图像上传事件

    Args:
        image: numpy数组，用户上传的图像

    Returns:
        click_image: 显示在点击区域的图像
        output_image: 显示在输出区域的图像（此时为None）
        status_text: 状态信息
    """
    if image is None:
        return None, None, "请先上传图像"

    # 缩放图像到512x512
    resized, transform_info = resize_image_keep_aspect(image, IMAGE_SIZE)

    # 保存状态
    app_state.original_image = image
    app_state.resized_image = resized
    app_state.transform_info = transform_info
    app_state.current_mask = None
    app_state.primary_object = None      # 清空主物体
    app_state.auxiliary_objects = []     # 清空辅助物体
    app_state.detection_results = None
    app_state.annotated_image = None

    return resized, None, "✅ 图像已上传！请设置置信度阈值并点击'检测物体'按钮"


def process_detect(conf_threshold):
    """
    处理物体检测事件

    Args:
        conf_threshold: float，置信度阈值

    Returns:
        click_image: 标注了检测结果的图像
        output_image: 输出图像（此时为None）
        status_text: 状态信息
    """
    if app_state.resized_image is None:
        return app_state.resized_image, None, "请先上传图像"

    # 执行YOLO检测
    detection_results, annotated_img, object_choices, info = detect_all_objects(
        app_state.resized_image, conf_threshold
    )

    if detection_results is None:
        return app_state.resized_image, None, info

    # 保存检测结果
    app_state.detection_results = detection_results
    app_state.annotated_image = annotated_img
    app_state.current_mask = None
    app_state.primary_object = None      # 清空主物体
    app_state.auxiliary_objects = []     # 清空辅助物体

    return annotated_img, None, info


def process_click(evt: gr.SelectData):
    """
    处理图像点击事件（支持主物体+辅助物体多选）

    - 第一个点击的物体 → 主物体（红色）：HED边缘删除，缓冲区中心
    - 后续点击的物体 → 辅助物体（蓝色）：保留HED边缘
    - 再次点击已选中的物体 → 取消选择

    Args:
        evt: Gradio SelectData事件，包含点击坐标

    Returns:
        click_image: 显示选中物体mask的图像
        output_image: 输出图像（此时为None）
        status_text: 状态信息
    """
    if app_state.resized_image is None:
        return app_state.resized_image, None, "请先上传图像"

    if app_state.detection_results is None:
        return app_state.resized_image, None, "请先点击'检测物体'按钮"

    # 获取点击坐标
    x, y = int(evt.index[0]), int(evt.index[1])

    # 获取检测结果
    masks = app_state.detection_results['masks']
    classes = app_state.detection_results['classes']
    confs = app_state.detection_results['confs']

    # 查找点击位置对应的物体
    # 【重要】按 mask 面积从小到大遍历，优先选择较小的物体
    # 这样当勺子在杯子上方时，点击重叠区域能选到勺子而不是杯子
    clicked_mask = None
    clicked_idx = -1

    # 计算每个 mask 的面积，并按面积排序
    mask_areas = [(i, np.sum(mask > 0.5)) for i, mask in enumerate(masks)]
    mask_areas_sorted = sorted(mask_areas, key=lambda x: x[1])  # 按面积从小到大排序

    for i, area in mask_areas_sorted:
        mask = masks[i]
        if mask[y, x] > 0.5:  # 点击位置在mask内
            clicked_mask = mask
            clicked_idx = i
            break

    if clicked_mask is None:
        # 没点到物体，显示当前选中状态
        total_count = (1 if app_state.primary_object else 0) + len(app_state.auxiliary_objects)
        if total_count > 0:
            return _create_selection_visualization(), None, _get_selection_info("")
        return app_state.annotated_image, None, f"点击位置 ({x}, {y}) 没有检测到物体，请点击绿框内的物体"

    # 获取物体信息
    class_name = yolo_model.names[int(classes[clicked_idx])]
    confidence = confs[clicked_idx]
    binary_mask = (clicked_mask > 0.5).astype(np.uint8)

    # 检查是否点击的是主物体
    if app_state.primary_object is not None:
        pri_mask, pri_name, pri_conf = app_state.primary_object
        if np.array_equal(pri_mask, binary_mask):
            # 取消主物体
            app_state.primary_object = None
            action = f"❌ 已取消主物体: {class_name}"
            # 如果有辅助物体，第一个升级为主物体
            if len(app_state.auxiliary_objects) > 0:
                app_state.primary_object = app_state.auxiliary_objects.pop(0)
                new_pri_name = app_state.primary_object[1]
                action += f"\n🔄 {new_pri_name} 升级为主物体"
            _update_combined_mask()
            return _create_selection_visualization(), None, _get_selection_info(action)

    # 检查是否点击的是辅助物体
    for i, (aux_mask, aux_name, aux_conf) in enumerate(app_state.auxiliary_objects):
        if np.array_equal(aux_mask, binary_mask):
            # 取消该辅助物体
            app_state.auxiliary_objects.pop(i)
            action = f"❌ 已取消辅助物体: {class_name}"
            _update_combined_mask()
            return _create_selection_visualization(), None, _get_selection_info(action)

    # 新物体，添加到选中列表
    if app_state.primary_object is None:
        # 作为主物体
        app_state.primary_object = (binary_mask, class_name, confidence)
        action = f"🎯 已设为主物体: {class_name} (置信度: {confidence:.2f})"
    else:
        # 作为辅助物体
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

    # 主物体：红色半透明覆盖（只在 mask 区域）
    if app_state.primary_object is not None:
        mask = app_state.primary_object[0]
        # 调试：打印 mask 的统计信息
        print(f"  📊 主物体 Mask 统计: min={mask.min()}, max={mask.max()}, unique={np.unique(mask)}, 面积={mask.sum()}")
        # 确保 mask 是二值的
        mask_binary = (mask > 0.5).astype(np.uint8)
        # 只在 mask 区域叠加红色（50% 透明度）
        red_overlay = np.zeros_like(vis_img)
        red_overlay[:, :] = (255, 0, 0)  # 红色
        # 混合：只在 mask=1 的区域进行混合
        vis_img[mask_binary == 1] = (
            vis_img[mask_binary == 1] * 0.5 + red_overlay[mask_binary == 1] * 0.5
        ).astype(np.uint8)

    # 辅助物体：蓝色半透明覆盖（只在 mask 区域）
    for aux_mask, _, _ in app_state.auxiliary_objects:
        aux_binary = (aux_mask > 0.5).astype(np.uint8)
        blue_overlay = np.zeros_like(vis_img)
        blue_overlay[:, :] = (0, 100, 255)  # 蓝色
        # 混合：只在 mask=1 的区域进行混合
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
                    use_spatial_varying, strength_sigma, use_custom_hed, custom_hed_image):
    """
    处理图像修复/补全事件

    这是核心处理函数，调用 inpaint_with_controlnet 进行图像补全。

    Args:
        prompt: str，文本提示
        steps: int，采样步数
        cfg_scale: float，CFG强度
        seed: int，随机种子
        gen_expand: float，生成区外扩（像素）
        expand_feather: float，外扩羽化宽度（像素）
        buffer_size: int，缓冲区大小（像素）
        use_spatial_varying: bool，是否启用空间变化强度
        strength_sigma: float，过渡带宽度
        use_custom_hed: bool，是否使用自定义 HED
        custom_hed_image: numpy数组，自定义 HED 图像

    Returns:
        output_image: 补全结果图像
        control_image: HED控制图
        mask_vis: 生成区可视化图
        soft_mask_vis: 空间变化噪音可视化图
        status_text: 状态信息
    """
    from scipy import ndimage

    if app_state.resized_image is None:
        return None, None, None, None, None, None, None, None, "请先上传图像"

    if app_state.current_mask is None:
        return None, None, None, None, None, None, None, None, "请先点击物体以生成mask"

    # 获取主物体 mask（用于 HED 边缘删除和缓冲区计算）
    primary_mask = None
    auxiliary_masks = None
    if app_state.primary_object is not None:
        primary_mask = app_state.primary_object[0].astype(np.float32)
        aux_count = len(app_state.auxiliary_objects)
        if aux_count > 0:
            # 获取所有辅助物体的 mask
            auxiliary_masks = [aux[0].astype(np.float32) for aux in app_state.auxiliary_objects]
            aux_names = [aux[1] for aux in app_state.auxiliary_objects]
            print(f"  🎯 主物体: {app_state.primary_object[1]}，辅助物体: {', '.join(aux_names)}")
        else:
            print(f"  🎯 主物体: {app_state.primary_object[1]}")

    # 反转mask（YOLO: 1=物体，ControlNet: 1=保留，0=修复）
    # 原始 YOLO mask：保持硬边界
    original_mask_gen = app_state.current_mask.astype(np.float32)  # 1=物体（生成区）
    mask_for_inpaint = 1 - original_mask_gen  # 1=保留，0=修复

    # 生成区外扩和羽化
    gen_expand = float(gen_expand)
    expand_feather = float(expand_feather)

    # 先确定基础 mask（是否外扩）
    if gen_expand > 0:
        # 1. 计算外扩后的硬边界 mask
        kernel_size = int(gen_expand * 2 + 1)
        if kernel_size % 2 == 0:
            kernel_size += 1
        kernel_size = max(3, kernel_size)  # 最小 3x3

        mask_gen_uint8 = (original_mask_gen * 255).astype(np.uint8)
        kernel_expand = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask_gen_expanded = cv2.dilate(mask_gen_uint8, kernel_expand, iterations=1)
        mask_expanded_binary = mask_gen_expanded.astype(np.float32) / 255.0

        # 调试信息
        orig_area = np.sum(original_mask_gen > 0.5)
        expanded_area = np.sum(mask_expanded_binary > 0.5)
        area_increase = expanded_area - orig_area
        print(f"  📐 外扩: 原始面积={orig_area}, 外扩后={expanded_area}, 增加={area_increase}像素, 核大小={kernel_size}x{kernel_size}")
        if area_increase <= 0:
            print(f"  ⚠️ 警告：面积没有增加！外扩可能未生效")

        # 【关键】外扩时避开辅助物体区域
        if auxiliary_masks is not None and len(auxiliary_masks) > 0:
            # 合并所有辅助物体的 mask
            aux_combined = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
            for aux_mask in auxiliary_masks:
                aux_combined = np.maximum(aux_combined, aux_mask.astype(np.float32))

            # 从外扩结果中排除辅助物体区域（但保留原始主物体mask）
            # 只排除"外扩部分"与辅助物体的重叠，不影响原始主物体
            expand_part = mask_expanded_binary - original_mask_gen
            expand_part = np.clip(expand_part, 0, 1)
            expand_part_protected = expand_part * (1 - aux_combined)  # 排除辅助物体
            mask_expanded_binary = original_mask_gen + expand_part_protected
            mask_expanded_binary = np.clip(mask_expanded_binary, 0, 1)
            print(f"  🛡️ 外扩保护: 避开 {len(auxiliary_masks)} 个辅助物体区域")

        # 使用外扩后的 mask
        mask_for_inpaint = 1 - mask_expanded_binary
        print(f"  🔄 生成区外扩: {gen_expand}px")

    # 处理自定义 HED
    custom_hed = None
    if use_custom_hed and custom_hed_image is not None:
        custom_hed = custom_hed_image
        print("  📤 使用自定义 HED 图")

    # 【关键】如果有外扩，primary_mask 也需要外扩（用于 HED 边缘删除）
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
        print(f"  🎯 主物体 mask 也已外扩 {gen_expand}px（用于 HED 删除）")

    # 最终 mask 统计
    final_gen_area = np.sum(mask_for_inpaint < 0.5)  # 0=生成区
    orig_gen_area = np.sum(original_mask_gen > 0.5)  # 原始物体区域
    print(f"  📊 最终: 原始生成区={orig_gen_area}, 最终生成区={final_gen_area}, 变化={final_gen_area - orig_gen_area}")

    # 开始修复
    start_time = time.time()
    hed_feather = int(expand_feather)  # HED 羽化参数
    result, control_map, mask_vis, soft_mask_vis = inpaint_with_controlnet(
        app_state.resized_image,
        mask_for_inpaint,
        prompt=prompt,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        buffer_size=buffer_size,
        hed_feather=hed_feather,  # HED 边缘羽化
        use_spatial_varying=use_spatial_varying,
        strength_sigma=strength_sigma,
        primary_mask=primary_mask_for_hed,  # 传递外扩后的主物体 mask
        auxiliary_masks=auxiliary_masks,  # 传递辅助物体 masks
        custom_hed=custom_hed,  # 传递自定义 HED
    )
    elapsed = time.time() - start_time

    # 构造状态信息
    gen_expand_text = f"生成区外扩: {gen_expand}px\n" if gen_expand > 0 else ""
    hed_feather_text = f"HED羽化: {hed_feather}\n" if hed_feather > 0 else ""
    spatial_text = f"空间变化强度: σ={strength_sigma}\n" if use_spatial_varying else ""
    hed_text = "HED: 自定义\n" if use_custom_hed and custom_hed_image is not None else ""

    info = f"✅ 生成完成！\n耗时: {elapsed:.2f} 秒\n步数: {steps}\nCFG: {cfg_scale}\n种子: {seed}\n{gen_expand_text}缓冲区: {buffer_size}px\n{hed_feather_text}{hed_text}{spatial_text}"

    # ========== 创建 mask 可视化图 ==========
    # 最终使用的 mask：mask_for_inpaint (1=保留, 0=生成)
    gen_mask = 1 - mask_for_inpaint  # 1=生成区, 0=保留区

    # 1. 原图 + mask 覆盖（mask 部分用黑色表示）
    img_with_mask = app_state.resized_image.copy()
    img_with_mask[gen_mask > 0.5] = 0  # 生成区域涂黑

    # 2. 纯 mask 图（mask 部分黑色，非 mask 部分白色）
    mask_binary = np.ones((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8) * 255
    mask_binary[gen_mask > 0.5] = 0  # 生成区域黑色

    # ========== 创建 256x256 配对图像（用于训练数据）==========
    TARGET_256 = 256

    # 3. 256x256 原图（从 512x512 缩放）
    img_256 = cv2.resize(app_state.resized_image, (TARGET_256, TARGET_256), interpolation=cv2.INTER_LANCZOS4)

    # 4. 256x256 黑白 mask（从 512x512 缩放，保持对应关系）
    # gen_mask: 1=生成区（黑色），0=保留区（白色）
    gen_mask_uint8 = (gen_mask * 255).astype(np.uint8)  # 1=255（生成区）
    gen_mask_256 = cv2.resize(gen_mask_uint8, (TARGET_256, TARGET_256), interpolation=cv2.INTER_NEAREST)
    # 二值化确保是纯黑白
    gen_mask_256 = (gen_mask_256 > 127).astype(np.uint8) * 255
    # 反转：生成区=黑色(0)，保留区=白色(255)
    mask_256 = 255 - gen_mask_256
    # 转为 3 通道方便显示和保存
    mask_256_rgb = np.stack([mask_256] * 3, axis=-1)

    print(f"  📐 已生成 256x256 配对图像: 原图 shape={img_256.shape}, mask shape={mask_256_rgb.shape}")

    return result, control_map, mask_vis, soft_mask_vis, img_with_mask, mask_binary, img_256, mask_256_rgb, info


def reset_state():
    """
    重置应用状态

    清除所有保存的中间数据，准备处理新图像。

    Returns:
        input_image, click_image, output_image, control_image, mask_vis, soft_mask_vis,
        img_with_mask, mask_binary, img_256, mask_256: 清空的图像组件
        status_text: 状态信息
    """
    app_state.original_image = None
    app_state.resized_image = None
    app_state.current_mask = None
    app_state.primary_object = None      # 清空主物体
    app_state.auxiliary_objects = []     # 清空辅助物体
    app_state.transform_info = None
    app_state.detection_results = None
    app_state.annotated_image = None

    return None, None, None, None, None, None, None, None, None, None, "已重置，请上传新图像"


# ==================== 创建 Gradio 界面 ====================

with gr.Blocks(title="ControlNet 物体擦除与修复") as demo:
    # ---------- 标题和说明 ----------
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

            # ---------- 3. 点击选择物体（支持多选） ----------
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

            # ---------- 自定义 HED ----------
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

            # ---------- 空间变化强度 ----------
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

            # ---------- 操作按钮 ----------
            inpaint_btn = gr.Button("🚀 开始生成", variant="primary", size="lg")
            reset_btn = gr.Button("🔄 重置", variant="secondary")

            # ---------- 随机种子（放最下面） ----------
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
                label="状态",
                value="请上传图像开始",
                lines=5
            )

    # ==================== 事件绑定 ====================

    # 上传图像 → 处理并显示
    input_image.upload(
        fn=process_upload,
        inputs=[input_image],
        outputs=[click_image, output_image, status_text]
    )

    # 点击检测按钮 → 执行YOLO检测
    detect_btn.click(
        fn=process_detect,
        inputs=[conf_threshold],
        outputs=[click_image, output_image, status_text]
    )

    # 点击图像 → 选择物体（支持多选）
    click_image.select(
        fn=process_click,
        inputs=None,
        outputs=[click_image, output_image, status_text]
    )

    # 清除选择按钮 → 清空已选物体
    clear_selection_btn.click(
        fn=clear_selection,
        inputs=[],
        outputs=[click_image, output_image, status_text]
    )

    # 点击生成按钮 → 执行图像补全
    inpaint_btn.click(
        fn=process_inpaint,
        inputs=[prompt, steps, cfg_scale, seed, gen_expand, expand_feather, buffer_size,
                use_spatial_varying, strength_sigma, use_custom_hed, custom_hed_image],
        outputs=[output_image, control_image, mask_vis_image, soft_mask_vis_image,
                 img_with_mask_image, mask_binary_image, img_256_image, mask_256_image, status_text]
    )

    # 点击重置按钮 → 清空状态
    reset_btn.click(
        fn=reset_state,
        inputs=[],
        outputs=[input_image, click_image, output_image, control_image,
                 mask_vis_image, soft_mask_vis_image, img_with_mask_image,
                 mask_binary_image, img_256_image, mask_256_image, status_text]
    )

    # ---------- 底部参数说明 ----------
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
    
    ## 🌊🎯 空间变化强度原理
    
    ```
    过渡宽度 σ 的起始位置：
    
    ┌──────────────────────────────────────────────────────┐
    │              保留区 (原图)                            │
    │                                                      │
    │   ←──── σ ────→│                                     │
    │   ┌─────────────┼───────────────────────────────┐    │
    │   │ strength=0  │ strength=1                    │    │
    │   │ (保留)      │ (边界)     ┌────────────┐     │    │
    │   │   过渡带    │            │  生成区     │     │    │
    │   │             │            │ strength=1 │     │    │
    │   │             │            └────────────┘     │    │
    │   └─────────────┼───────────────────────────────┘    │
    │                 │                                    │
    │            边界（起点）                               │
    └──────────────────────────────────────────────────────┘
    
    σ = 从【生成区边界】向【保留区内部】延伸的距离
    σ = 0：硬边界（无过渡）
    σ = 80px：80像素宽的过渡带
    ```
    
    ## 🎯 可视化图说明
    
    | 图像 | 说明 |
    |------|------|
    | **生成区可视化** | 🔴红色=生成区<br>🟡黄色=缓冲区<br>🔵蓝色=保留区 |
    | **强度分布图** | 🔴红色=strength高（生成）<br>🔵蓝色=strength低（保留） |
    
    **支持的物体类别：** YOLO COCO 80类（人、车、动物、家具、电子产品等）
    """)


# ==================== 启动服务 ====================
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",  # 本地访问
        server_port=7860,          # 端口号
        share=False                # 不创建公共链接
    )
