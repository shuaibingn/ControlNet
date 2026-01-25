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
                            dilation_size=21, feather_size=41, blur_range=0,
                            two_stage=False, custom_hed=None,
                            # Soft Mask 参数
                            use_soft_mask=True, soft_mask_sigma=30.0):
    """
    使用ControlNet HED进行图像修复

    Args:
        image: numpy数组 (H, W, 3)，范围 [0, 255]
        mask: numpy数组 (H, W)，1=保留，0=修复
        prompt: 文本提示
        steps: 采样步数
        cfg_scale: CFG引导强度
        seed: 随机种子
        dilation_size: 膨胀核大小（扩大修复边界）
        feather_size: 羽化范围（边缘模糊程度）
        blur_range: 虚化范围（对修复区域周围应用模糊，0=不虚化）
        two_stage: 两阶段补全（先补全HED图，再用完整HED引导补全原图）
        custom_hed: 自定义HED图（可选），如果提供则直接使用，不自动提取

        # Soft Mask 参数（边界感知）
        use_soft_mask: 是否使用 soft mask（边界平滑过渡）
        soft_mask_sigma: soft mask 的过渡宽度（越大过渡越平滑）

    Returns:
        result: numpy数组 (H, W, 3)，范围 [0, 255]
        control_map: HED控制图
        soft_mask_heatmap: Soft Mask 热力图（如果启用），否则为 None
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

    # 4. 创建羽化mask（膨胀 + 高斯模糊）
    # 4.1 反转mask（0=保留，1=修复）
    mask_invert = 1.0 - mask
    mask_invert_uint8 = (mask_invert * 255).astype(np.uint8)

    # 4.2 膨胀操作 - 扩大修复区域边界
    if dilation_size > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_size, dilation_size))
        mask_dilated = cv2.dilate(mask_invert_uint8, kernel, iterations=1)
    else:
        mask_dilated = mask_invert_uint8

    # 4.3 高斯模糊 - 羽化边缘（创建平滑过渡）
    if feather_size > 0:
        # 确保 feather_size 是奇数
        if feather_size % 2 == 0:
            feather_size += 1
        mask_feathered = cv2.GaussianBlur(mask_dilated, (feather_size, feather_size), 0)
    else:
        mask_feathered = mask_dilated

    # 4.4 转换回 [0, 1] 范围，并反转（1=保留，0=修复）
    mask_smooth = 1.0 - (mask_feathered.astype(np.float32) / 255.0)

    # 4.5 使用羽化后的mask过滤HED控制图
    # 如果是自定义 HED，用户可能已经处理好了，直接使用
    if custom_hed is not None:
        print("  💡 使用完整的自定义 HED（不进行 mask 过滤）")
        # 直接使用自定义 HED，不进行 mask 过滤
        if hed_map.ndim == 2:
            hed_control_base = np.stack([hed_map] * 3, axis=-1).astype(np.float32) / 255.0
        else:
            hed_control_base = hed_map.astype(np.float32) / 255.0

        # 用于显示的过滤版本
        hed_filtered = hed_map
    else:
        # 自动提取的 HED 需要用 mask 过滤
        if hed_map.ndim == 2:
            hed_filtered = (hed_map.astype(np.float32) / 255.0) * mask_smooth
            hed_filtered = (hed_filtered * 255).astype(np.uint8)
            hed_control_base = np.stack([hed_filtered] * 3, axis=-1).astype(np.float32) / 255.0
        else:
            mask_3ch = np.stack([mask_smooth, mask_smooth, mask_smooth], axis=-1)
            hed_filtered = (hed_map.astype(np.float32) / 255.0) * mask_3ch
            hed_control_base = (hed_filtered * 255).astype(np.uint8).astype(np.float32) / 255.0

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

    # 8. DDIM采样（使用 soft mask 版本）
    seed_everything(seed)

    print(f"  采样参数: soft_mask={use_soft_mask}, sigma={soft_mask_sigma}")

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
            # Soft mask 参数
            use_soft_mask=use_soft_mask,
            soft_mask_sigma=soft_mask_sigma,
        )

        # 解码
        x_samples = controlnet_model.decode_first_stage(samples)

    # 9. 转换回图像
    result = x_samples.cpu().numpy()[0]
    result = np.transpose(result, (1, 2, 0))
    result = ((result + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    # 9.5 🔑 关键步骤：用原图的保留区域覆盖生成结果
    # 避免保留区域经过 VAE 编码/解码后变糊
    # mask: 1=保留，0=修复
    # 在保留区域使用原图，在修复区域使用生成结果，边界平滑过渡
    soft_mask_heatmap = None  # 初始化热力图变量

    if use_soft_mask:
        # 使用 soft mask 进行像素级混合
        # 在像素空间创建 soft mask（sigma 可以更小一些，因为这是最终混合）
        pixel_soft_mask = create_soft_mask_from_binary(mask, sigma=soft_mask_sigma / 8, method='linear')
        pixel_soft_mask_3ch = np.stack([pixel_soft_mask] * 3, axis=-1)
        # soft_mask: 1=保留原图，0=使用生成
        result = (image * pixel_soft_mask_3ch + result * (1.0 - pixel_soft_mask_3ch)).astype(np.uint8)

        # 🎨 生成 Soft Mask 热力图
        # 将 soft mask 转换为热力图（使用 OpenCV 的 JET colormap）
        # pixel_soft_mask: 0~1, 需要转换为 0~255
        soft_mask_uint8 = (pixel_soft_mask * 255).astype(np.uint8)
        soft_mask_heatmap = cv2.applyColorMap(soft_mask_uint8, cv2.COLORMAP_JET)
        soft_mask_heatmap = cv2.cvtColor(soft_mask_heatmap, cv2.COLOR_BGR2RGB)  # 转换为 RGB

        print(f"  🎨 Soft Mask 热力图已生成 (范围: {pixel_soft_mask.min():.3f} ~ {pixel_soft_mask.max():.3f})")
    else:
        # 硬切换：保留区域直接用原图
        mask_3ch = np.stack([mask] * 3, axis=-1)
        result = (image * mask_3ch + result * (1.0 - mask_3ch)).astype(np.uint8)

    # 10. 可选的虚化处理
    if blur_range > 0:
        # 10.1 创建虚化区域mask（扩大修复区域）
        mask_invert_blur = (1.0 - mask * 255).astype(np.uint8)

        # 膨胀以扩大虚化范围
        blur_kernel_size = blur_range * 2 + 1  # 转换为核大小
        blur_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (blur_kernel_size, blur_kernel_size))
        blur_mask_dilated = cv2.dilate(mask_invert_blur, blur_kernel, iterations=1)

        # 羽化虚化mask（创建渐变过渡）
        blur_feather_size = blur_range + 10
        if blur_feather_size % 2 == 0:
            blur_feather_size += 1
        blur_mask_feathered = cv2.GaussianBlur(blur_mask_dilated, (blur_feather_size, blur_feather_size), 0)
        blur_mask_smooth = blur_mask_feathered.astype(np.float32) / 255.0

        # 10.2 对修复结果应用高斯模糊
        blur_kernel_size_img = blur_range // 2 * 2 + 1  # 确保是奇数
        if blur_kernel_size_img < 3:
            blur_kernel_size_img = 3
        result_blurred = cv2.GaussianBlur(result, (blur_kernel_size_img, blur_kernel_size_img), 0)

        # 10.3 使用渐变mask混合原图和模糊图
        blur_mask_3ch = np.stack([blur_mask_smooth, blur_mask_smooth, blur_mask_smooth], axis=-1)
        result = (result_blurred * blur_mask_3ch + result * (1.0 - blur_mask_3ch)).astype(np.uint8)

    return result, hed_filtered, soft_mask_heatmap


# ==================== Gradio 界面逻辑 ====================
class AppState:
    def __init__(self):
        self.original_image = None
        self.resized_image = None
        self.current_mask = None
        self.transform_info = None  # 用于坐标转换
        self.detection_results = None  # YOLO检测结果
        self.annotated_image = None  # 标注后的图像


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


def process_inpaint(prompt, steps, cfg_scale, seed, dilation_size, feather_size, blur_range, two_stage,
                    use_custom_hed, custom_hed_image,
                    use_soft_mask, soft_mask_sigma):
    """处理图像修复"""
    if app_state.resized_image is None:
        return None, None, None, "请先上传图像"

    if app_state.current_mask is None:
        return None, None, None, "请先点击物体以生成mask"

    # 反转mask（YOLO: 1=物体，ControlNet: 1=保留，0=修复）
    mask_for_inpaint = 1 - app_state.current_mask

    # 处理自定义 HED 图
    custom_hed = None
    if use_custom_hed and custom_hed_image is not None:
        custom_hed = custom_hed_image
        print("✨ 使用用户上传的自定义 HED 图")

    # 开始修复
    start_time = time.time()
    result, control_map, soft_mask_heatmap = inpaint_with_controlnet(
        app_state.resized_image,
        mask_for_inpaint,
        prompt=prompt,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        dilation_size=dilation_size,
        feather_size=feather_size,
        blur_range=blur_range,
        two_stage=two_stage,
        custom_hed=custom_hed,
        use_soft_mask=use_soft_mask,
        soft_mask_sigma=soft_mask_sigma,
    )
    elapsed = time.time() - start_time

    mode_text = "两阶段补全" if two_stage else "单阶段"
    hed_source = "自定义HED" if (use_custom_hed and custom_hed_image is not None) else "自动提取"
    soft_mask_text = f"✅ σ={soft_mask_sigma}" if use_soft_mask else "❌ 禁用"

    info = f"✅ 修复完成！\n耗时: {elapsed:.2f} 秒\n模式: {mode_text}\nHED来源: {hed_source}\n步数: {steps}\nCFG: {cfg_scale}\n种子: {seed}\n膨胀: {dilation_size}\n羽化: {feather_size}"
    if blur_range > 0:
        info += f"\n虚化: {blur_range}"
    info += f"\n\n🎯 边界感知 Soft Mask: {soft_mask_text}"

    return result, control_map, soft_mask_heatmap, info


def reset_state():
    """重置状态"""
    app_state.original_image = None
    app_state.resized_image = None
    app_state.current_mask = None
    app_state.transform_info = None
    app_state.detection_results = None
    app_state.annotated_image = None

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

            gr.Markdown("### 5️⃣ 边缘处理（高级）")
            with gr.Row():
                dilation_size = gr.Slider(
                    label="膨胀大小",
                    minimum=0,
                    maximum=51,
                    value=21,
                    step=2,
                    info="扩大修复边界，避免边缘物体残留（默认已加大）"
                )
                feather_size = gr.Slider(
                    label="羽化强度",
                    minimum=0,
                    maximum=101,
                    value=41,
                    step=2,
                    info="边缘模糊程度，越大过渡越平滑（默认已加大）"
                )

            with gr.Row():
                blur_range = gr.Slider(
                    label="虚化范围",
                    minimum=0,
                    maximum=50,
                    value=0,
                    step=5,
                    info="对修复区域周围应用模糊，0=不虚化"
                )
                two_stage = gr.Checkbox(
                    label="两阶段补全",
                    value=False,
                    info="先补全HED图，再用完整HED引导原图（质量更高但耗时约2倍）"
                )

            gr.Markdown("### 6️⃣ 🎯 边界感知 Soft Mask（推荐）")
            gr.Markdown("""
            **改动1：使用 distance transform 创建平滑边界过渡**
            - 原理：`w = distance_to_boundary / σ`，而非硬切换 `mask * x_known + (1-mask) * x_gen`
            - 效果：边界自然、减少硬断裂、提升结构连续性
            """)
            use_soft_mask = gr.Checkbox(
                label="启用 Soft Mask",
                value=True,
                info="使用 distance transform 创建平滑边界过渡（强烈推荐）"
            )
            soft_mask_sigma = gr.Slider(
                label="Soft Mask σ（过渡宽度）",
                minimum=5,
                maximum=100,
                value=30,
                step=5,
                info="控制边界过渡的宽度，越大过渡越平滑（像素单位，在潜在空间会缩放）"
            )

            gr.Markdown("### 7️⃣ 自定义 HED 控制图（可选）")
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

            inpaint_btn = gr.Button("🚀 开始修复", variant="primary", size="lg")
            reset_btn = gr.Button("🔄 重置", variant="secondary")

        with gr.Column(scale=1):
            gr.Markdown("### 📊 结果")
            output_image = gr.Image(
                label="修复结果",
                type="numpy"
            )

            control_image = gr.Image(
                label="HED控制图（已过滤）",
                type="numpy"
            )

            gr.Markdown("### 🎯 Soft Mask 热力图")
            soft_mask_image = gr.Image(
                label="Soft Mask 热力图（蓝=生成区域，红=保留区域）",
                type="numpy"
            )
            gr.Markdown("""
            **热力图说明：**
            - 🔴 **红色区域**：保留原图（权重接近 1）
            - 🔵 **蓝色区域**：使用生成结果（权重接近 0）
            - 🟡 **黄/绿过渡**：边界平滑过渡区域
            - 过渡宽度由 σ 参数控制
            """)

            status_text = gr.Textbox(
                label="状态",
                value="请上传图像开始",
                lines=8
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
        inputs=None,  # select 事件会自动传递 SelectData
        outputs=[click_image, output_image, status_text]
    )

    # 切换自定义 HED 选项时，显示/隐藏上传组件
    use_custom_hed.change(
        fn=lambda x: gr.update(visible=x),
        inputs=[use_custom_hed],
        outputs=[custom_hed_upload]
    )

    # 开始修复
    inpaint_btn.click(
        fn=process_inpaint,
        inputs=[prompt, steps, cfg_scale, seed, dilation_size, feather_size, blur_range, two_stage,
                use_custom_hed, custom_hed_upload,
                use_soft_mask, soft_mask_sigma],
        outputs=[output_image, control_image, soft_mask_image, status_text]
    )

    # 重置
    reset_btn.click(
        fn=reset_state,
        inputs=[],
        outputs=[input_image, click_image, output_image, control_image, soft_mask_image, status_text]
    )

    gr.Markdown("""
    ---
    **使用提示：**
    
    **基础参数：**
    - **检测颗粒度**：0.25为默认值，降低可检测更多物体（可能包含误检），提高可得到更精确的检测结果
    - **物体选择**：检测后会显示绿框标注，点击绿框内的物体即可选择，选中后会显示红色半透明遮罩
    - **修复参数**：建议步数 50-80，CFG Scale 7-12
    
    **边缘处理：**
    - **膨胀大小**：**21为默认值**（已加大），可扩展到 0-51，确保完全覆盖物体边缘
    - **羽化强度**：**41为默认值**（已加大），可扩展到 0-101，创建超平滑过渡
    - **虚化范围**：0为默认（不虚化），增加可对修复区域周围应用模糊，让结果更柔和自然
    
    ---
    
    ## 🆕 新增功能（v2.0）
    
    ### 🎯 边界感知的 Soft Mask（强烈推荐）
    
    **原理：**
    ```
    ❌ 之前: x = mask * x_known + (1 - mask) * x_gen  （硬切换）
    ✅ 现在: w = distance_transform(mask) / σ        （平滑过渡）
            x = w * x_known + (1 - w) * x_gen
    ```
    
    **参数说明：**
    - **启用 Soft Mask**：默认开启，使用 distance transform 计算每个像素到边界的距离
    - **σ（过渡宽度）**：控制边界过渡的平滑程度
      - 小值（5-15）：过渡较硬，适合边界清晰的场景
      - 中值（20-40）：推荐值，平衡过渡和保真度
      - 大值（50-100）：过渡非常平滑，适合需要大范围融合的场景
    
    **效果：**
    - ✅ 边界自然，无硬断裂
    - ✅ 结构连续性大幅提升
    - ✅ 几乎无额外计算开销
    
    ---
    
    **两阶段补全（推荐）：**
    - ✅ **启用**：先补全 HED 边缘图，再用完整的边缘引导原图补全
      - 优点：边缘连续性更好，结构更合理，质量更高
      - 缺点：耗时约 2 倍（需要运行两次采样）
    - ❌ **禁用**：直接用过滤后的 HED 引导原图补全（传统方法）
      - 优点：速度快，适合快速预览
      - 缺点：修复区域可能缺少边缘结构
    
    **自定义 HED 控制图（高级）：**
    - 如果对自动提取的 HED 不满意，可以上传自己的边缘图
    - 支持任何边缘检测方法：Canny、HED、XDoG、手绘等
    - 图片会自动调整到合适尺寸
    - 推荐使用黑底白边的灰度图（更清晰的控制效果）
    
    **工作流程对比：**
    
    单阶段（传统）:
    ```
    原图 → 提取HED → 过滤HED(保留区域) → 补全原图
    ```
    
    两阶段（新方法）:
    ```
    原图 → 提取HED → 过滤HED → 补全HED图 → 用完整HED → 补全原图
                                    ↑                  ↑
                              边缘连续完整        结构引导更好
    ```
    
    **推荐配置：**
    
    | 场景 | Soft Mask | σ | 两阶段 |
    |------|-----------|---|--------|
    | 快速预览 | ✅ | 30 | ❌ |
    | 标准质量 | ✅ | 30 | ✅ |
    | 高质量 | ✅ | 40 | ✅ |
    | 最高质量 | ✅ | 50 | ✅ |
    
    **调节建议：**
    - 如果还有边缘残留 → 增加膨胀大小（如 25-31）
    - 如果边界还明显 → 启用 Soft Mask 并增加 σ
    - 如果想要更柔和 → 增加虚化范围（如 10-20）
    - 如果追求质量 → 启用两阶段补全 + Soft Mask
    
    **支持的物体类别：** YOLO COCO 80类（人、车、动物、家具、电子产品等）
    """)

# ==================== 启动 ====================
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False
    )
