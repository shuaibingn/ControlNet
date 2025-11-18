"""
简单的 Gradio Inpainting 界面

功能：
1. 上传图像
2. 自动检测物体（YOLO）或手动上传掩码
3. 点击选择要擦除的物体
4. 选择修复模式（DDIM 或 RePaint）
5. 调整参数并查看修复结果

使用方法：
    python gradio_simple_inpaint.py
"""

import gradio as gr
import torch
import numpy as np
from PIL import Image
import cv2
from ultralytics import YOLO
from cldm.model import create_model, load_state_dict
from cldm.ddim_hacked import DDIMSampler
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
print("  加载 ControlNet 模型...")
controlnet_model = create_model(MODEL_CONFIG).cpu()
controlnet_model.load_state_dict(load_state_dict(MODEL_WEIGHT, location=DEVICE))
controlnet_model = controlnet_model.to(DEVICE)
ddim_sampler = DDIMSampler(controlnet_model)
print("  ✅ ControlNet 加载完成")

# 加载 YOLO
print("  加载 YOLO 分割模型...")
yolo_model = YOLO(YOLO_MODEL)
print("  ✅ YOLO 加载完成")

print("  使用纯 Inpainting 模式（无条件控制）")
print("✅ 所有模型加载完成！\n")


# ==================== 全局状态 ====================
class AppState:
    def __init__(self):
        self.original_image = None
        self.detection_results = None
        self.current_mask = None


app_state = AppState()


# ==================== 工具函数 ====================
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

    return canvas


def resize_image(img, size=512):
    """调整图像大小"""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    img = img.resize((size, size))
    return np.array(img)


def preprocess_image(img):
    """预处理图像到 [-1, 1] 范围"""
    img = img.astype(np.float32) / 127.5 - 1.0
    return img


def preprocess_mask(mask):
    """预处理掩码到 [0, 1] 范围，1=保留，0=修复"""
    if mask.ndim == 3:
        mask = mask[:, :, 0]  # 取第一个通道
    mask = mask.astype(np.float32) / 255.0
    mask = (mask > 0.5).astype(np.float32)  # 二值化
    return mask


def detect_all_objects(image, conf_threshold=0.25):
    """
    使用YOLO检测图像中的所有物体

    Args:
        image: numpy数组 (H, W, 3)
        conf_threshold: 置信度阈值

    Returns:
        detection_results: 检测结果字典
        annotated_image: 标注后的图像
        info: 信息文本
    """
    h, w = image.shape[:2]

    # YOLO分割推理
    results = yolo_model(image, conf=conf_threshold, verbose=False)

    if len(results) == 0 or results[0].masks is None:
        return None, image, "未检测到任何物体，请降低置信度阈值"

    # 获取所有masks
    masks = results[0].masks.data.cpu().numpy()
    boxes = results[0].boxes.xyxy.cpu().numpy()
    classes = results[0].boxes.cls.cpu().numpy()
    confs = results[0].boxes.conf.cpu().numpy()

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

    for i, (box, cls, conf) in enumerate(zip(boxes, classes, confs)):
        class_name = yolo_model.names[int(cls)]
        x1, y1, x2, y2 = box.astype(int)

        # 绘制边界框
        color = (0, 255, 0)
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)

        # 绘制标签
        label = f"{i+1}. {class_name} {conf:.2f}"
        cv2.putText(annotated_img, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    info = f"✅ 检测到 {len(masks_resized)} 个物体！\n请点击绿框内的物体以生成掩码"

    return detection_results, annotated_img, info


# ==================== 界面处理函数 ====================
def process_upload(image):
    """处理上传的图像"""
    if image is None:
        return None, None, "请先上传图像"

    # 调整大小
    resized = resize_image_keep_aspect(image, IMAGE_SIZE)

    # 保存状态
    app_state.original_image = resized
    app_state.detection_results = None
    app_state.current_mask = None

    return resized, None, "✅ 图像已上传！\n\n请选择：\n1. 点击'检测物体'自动生成掩码\n2. 或手动上传掩码图像"


def process_detect(image, conf_threshold):
    """处理物体检测"""
    if image is None:
        return None, None, "请先上传图像"

    if app_state.original_image is None:
        return None, None, "请先上传图像"

    # 使用 resize 后的图像进行检测（确保尺寸一致）
    detection_results, annotated_img, info = detect_all_objects(app_state.original_image, conf_threshold)

    if detection_results is None:
        return app_state.original_image, None, info

    # 保存检测结果
    app_state.detection_results = detection_results

    return annotated_img, None, info


def process_click(evt: gr.SelectData):
    """处理点击事件 - 根据点击位置选择物体"""
    if app_state.original_image is None:
        return None, None, "请先上传图像"

    if app_state.detection_results is None:
        return None, None, "请先点击'检测物体'按钮"

    # 获取点击坐标
    x, y = int(evt.index[0]), int(evt.index[1])

    # 在检测结果中找到点击位置对应的物体
    masks = app_state.detection_results['masks']
    classes = app_state.detection_results['classes']
    confs = app_state.detection_results['confs']

    clicked_mask = None
    clicked_idx = -1

    for i, mask in enumerate(masks):
        if mask[y, x] > 0.5:
            clicked_mask = mask
            clicked_idx = i
            break

    if clicked_mask is None:
        return None, None, f"点击位置 ({x}, {y}) 没有检测到物体，\n请点击绿框内的物体"

    # 二值化mask
    binary_mask = (clicked_mask > 0.5).astype(np.uint8)

    # 保存mask（反转：YOLO的1是物体，我们需要0是修复）
    app_state.current_mask = binary_mask

    # 创建掩码可视化（黑色=修复区域）
    mask_vis = (1 - binary_mask) * 255
    mask_vis = np.stack([mask_vis] * 3, axis=-1).astype(np.uint8)

    # 创建叠加可视化（红色半透明）
    overlay = app_state.original_image.copy()
    red_mask = np.zeros_like(overlay)
    red_mask[:, :, 0] = 255

    # 确保 mask 尺寸与 overlay 一致
    if binary_mask.shape != overlay.shape[:2]:
        binary_mask = cv2.resize(binary_mask, (overlay.shape[1], overlay.shape[0]), interpolation=cv2.INTER_NEAREST)

    mask_3ch = np.stack([binary_mask, binary_mask, binary_mask], axis=-1).astype(np.uint8)
    overlay = cv2.addWeighted(overlay, 0.7, red_mask * mask_3ch, 0.3, 0)

    # 获取物体信息
    class_name = yolo_model.names[int(classes[clicked_idx])]
    confidence = confs[clicked_idx]

    info = f"✅ 已选择: {class_name} (置信度: {confidence:.2f})\n\n"
    info += f"修复区域比例: {binary_mask.mean():.2%}\n\n"
    info += "现在可以调整参数并点击'开始修复'"

    return overlay, mask_vis, info


def process_manual_mask(mask_image):
    """处理手动上传的掩码"""
    if mask_image is None:
        return None, "请上传掩码图像"

    # 调整大小
    mask_resized = resize_image(mask_image, IMAGE_SIZE)

    # 预处理掩码（白色=保留，黑色=修复）
    mask_normalized = preprocess_mask(mask_resized)

    # 反转：我们存储的是物体mask（1=物体，0=背景）
    binary_mask = (mask_normalized > 0.5).astype(np.uint8)

    # 保存
    app_state.current_mask = 1 - binary_mask  # 反转：1=物体（要修复）

    # 创建可视化
    mask_vis = (1 - app_state.current_mask) * 255
    mask_vis = np.stack([mask_vis] * 3, axis=-1).astype(np.uint8)

    info = f"✅ 掩码已上传！\n\n修复区域比例: {app_state.current_mask.mean():.2%}\n\n现在可以点击'开始修复'"

    return mask_vis, info


# ==================== Inpainting 函数 ====================
def inpaint_image(prompt, steps, cfg_scale, seed, use_repaint, jump_length, jump_n_sample):
    """
    使用纯 Inpainting 模式进行图像修复

    Args:
        prompt: 文本提示
        steps: 采样步数
        cfg_scale: CFG引导强度
        seed: 随机种子
        use_repaint: 是否使用 RePaint 重采样
        jump_length: RePaint 跳跃长度
        jump_n_sample: RePaint 重采样次数

    Returns:
        result: numpy数组 (H, W, 3)，范围 [0, 255]
        info: 信息文本
    """
    try:
        # 检查状态
        if app_state.original_image is None:
            return None, "❌ 请先上传图像"

        if app_state.current_mask is None:
            return None, "❌ 请先生成或上传掩码"

        # 1. 获取图像和掩码
        image = app_state.original_image
        mask = app_state.current_mask

        # 2. 预处理（mask: 1=物体要修复，0=背景保留 -> 反转为 1=保留，0=修复）
        img_normalized = preprocess_image(image)
        mask_normalized = 1.0 - mask.astype(np.float32)  # 反转

        # 3. 转换为张量
        img_tensor = torch.from_numpy(img_normalized).float().to(DEVICE)
        img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)

        mask_tensor = torch.from_numpy(mask_normalized).float().to(DEVICE)
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

        # 4. 编码到潜在空间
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

        # 5. 准备条件（无 ControlNet 控制）
        text_embedding = controlnet_model.get_learned_conditioning([prompt])
        unconditional_embedding = controlnet_model.get_learned_conditioning([""])

        # 关闭 ControlNet 控制
        controlnet_model.control_scales = [0.0] * 13

        # 纯 inpainting 模式：c_concat 设置为 None（不使用 ControlNet 控制）
        # 注意：c_crossattn 必须在前面，因为 ddim_hacked.py 会检查第一个键的 shape
        cond = {
            "c_crossattn": [text_embedding],
            "c_concat": None  # 必须是 None，而不是 [None]
        }
        un_cond = {
            "c_crossattn": [unconditional_embedding],
            "c_concat": None
        }

        # 6. 采样
        seed_everything(seed)
        start_time = time.time()

        with torch.no_grad():
            if use_repaint:
                # 使用 RePaint 重采样
                print(f"  使用 RePaint 重采样 (jump_length={jump_length}, jump_n_sample={jump_n_sample})")
                samples, _ = ddim_sampler.sample_with_repaint(
                    S=steps,
                    batch_size=1,
                    shape=(4, IMAGE_SIZE // 8, IMAGE_SIZE // 8),
                    conditioning=cond,
                    mask=mask_latent,
                    x0=x0_latent,
                    unconditional_conditioning=un_cond,
                    unconditional_guidance_scale=cfg_scale,
                    jump_length=jump_length,
                    jump_n_sample=jump_n_sample,
                    verbose=False,
                )
            else:
                # 使用标准 DDIM 采样
                print(f"  使用标准 DDIM Inpainting")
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

            # 解码
            x_samples = controlnet_model.decode_first_stage(samples)

        # 7. 转换回图像
        result = x_samples.cpu().numpy()[0]
        result = np.transpose(result, (1, 2, 0))
        result = ((result + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

        elapsed = time.time() - start_time

        # 8. 生成信息
        method = "RePaint 重采样" if use_repaint else "DDIM Inpainting"
        info = f"✅ 修复完成！\n\n"
        info += f"方法: {method}\n"
        info += f"耗时: {elapsed:.2f} 秒\n"
        info += f"步数: {steps}\n"
        info += f"CFG Scale: {cfg_scale}\n"
        info += f"种子: {seed}\n"
        info += f"修复区域比例: {mask.mean():.2%}"

        if use_repaint:
            info += f"\n跳跃长度: {jump_length}\n"
            info += f"重采样次数: {jump_n_sample}"

        return result, info

    except Exception as e:
        import traceback
        error_info = f"❌ 修复失败！\n\n错误信息:\n{str(e)}\n\n{traceback.format_exc()}"
        print(error_info)
        return None, error_info


# ==================== 创建 Gradio 界面 ====================
with gr.Blocks(title="纯 Inpainting 图像修复") as demo:
    gr.Markdown("""
    # 🎨 智能 Inpainting 图像修复
    
    **功能：**
    1. 上传图像
    2. 自动检测物体（YOLO）或手动上传掩码
    3. 点击选择要擦除的物体
    4. 选择修复模式（DDIM 或 RePaint）
    5. 调整参数并查看结果
    
    **修复模式：**
    - **DDIM Inpainting**: 快速修复，适合简单场景
    - **RePaint 重采样**: 高质量修复，适合复杂场景
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1️⃣ 上传图像")
            input_image = gr.Image(
                label="上传图像",
                type="numpy"
            )

            gr.Markdown("### 2️⃣ 生成掩码")

            with gr.Tab("🤖 自动检测（YOLO）"):
                conf_threshold = gr.Slider(
                    label="检测颗粒度（置信度阈值）",
                    minimum=0.1,
                    maximum=0.9,
                    value=0.25,
                    step=0.05,
                    info="越低检测越多物体"
                )
                detect_btn = gr.Button("🔍 检测物体", variant="primary")

                detection_image = gr.Image(
                    label="点击绿框内的物体",
                    type="numpy",
                    interactive=True
                )

            with gr.Tab("✋ 手动上传"):
                input_mask = gr.Image(
                    label="上传掩码（白色=保留，黑色=修复）",
                    type="numpy"
                )
                upload_mask_btn = gr.Button("📤 使用此掩码")

            gr.Markdown("### 3️⃣ 修复参数")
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
                    step=1,
                    info="越多质量越好，但耗时更长"
                )
                cfg_scale = gr.Slider(
                    label="CFG Scale",
                    minimum=1.0,
                    maximum=20.0,
                    value=9.0,
                    step=0.5,
                    info="文本引导强度"
                )

            seed = gr.Number(
                label="随机种子",
                value=42,
                precision=0,
                info="固定种子可复现结果"
            )

            gr.Markdown("### 4️⃣ RePaint 设置（可选）")
            use_repaint = gr.Checkbox(
                label="使用 RePaint 重采样",
                value=False,
                info="启用可提高质量，但耗时约 5-10 倍"
            )

            with gr.Row():
                jump_length = gr.Slider(
                    label="跳跃长度",
                    minimum=1,
                    maximum=20,
                    value=10,
                    step=1,
                    info="回跳步数，越大修复越细致"
                )
                jump_n_sample = gr.Slider(
                    label="重采样次数",
                    minimum=1,
                    maximum=20,
                    value=10,
                    step=1,
                    info="重采样次数，越多越稳定"
                )

            inpaint_btn = gr.Button("🚀 开始修复", variant="primary", size="lg")

        with gr.Column(scale=1):
            gr.Markdown("### 📊 结果")
            output_image = gr.Image(
                label="修复结果",
                type="numpy"
            )

            gr.Markdown("### 🎭 掩码预览")
            mask_preview = gr.Image(
                label="掩码（黑色=修复区域）",
                type="numpy"
            )

            status_text = gr.Textbox(
                label="状态信息",
                value="请上传图像",
                lines=8
            )

    # ==================== 事件绑定 ====================
    # 上传图像
    input_image.upload(
        fn=process_upload,
        inputs=[input_image],
        outputs=[detection_image, mask_preview, status_text]
    )

    # 检测物体
    detect_btn.click(
        fn=process_detect,
        inputs=[input_image, conf_threshold],
        outputs=[detection_image, mask_preview, status_text]
    )

    # 点击选择物体
    detection_image.select(
        fn=process_click,
        inputs=None,
        outputs=[detection_image, mask_preview, status_text]
    )

    # 手动上传掩码
    upload_mask_btn.click(
        fn=process_manual_mask,
        inputs=[input_mask],
        outputs=[mask_preview, status_text]
    )

    # 开始修复
    inpaint_btn.click(
        fn=inpaint_image,
        inputs=[prompt, steps, cfg_scale, seed, use_repaint, jump_length, jump_n_sample],
        outputs=[output_image, status_text]
    )

    gr.Markdown("""
    ---
    **使用提示：**
    
    📌 **掩码生成方式**：
    1. **自动检测（推荐）**：
       - 点击"检测物体"自动识别所有物体
       - 点击绿框内的物体生成掩码
       - 可调节置信度阈值控制检测精度
    
    2. **手动上传**：
       - 上传掩码图像（白色=保留，黑色=修复）
       - 适合精确控制修复区域
    
    ⚙️ **参数建议**：
    
    | 场景 | 模式 | 步数 | CFG | 耗时 |
    |------|------|------|-----|------|
    | 快速预览 | DDIM | 30-40 | 7-9 | 5-10秒 |
    | 日常使用 | DDIM | 50-60 | 9-11 | 10-20秒 |
    | 高质量 | RePaint | 50-60 | 9-11 | 40-60秒 |
    | 极致质量 | RePaint | 70-80 | 10-12 | 60-90秒 |
    
    💡 **技巧**：
    - 固定种子可以对比不同参数的效果
    - 文本提示越详细，结果越好
    - RePaint 适合复杂纹理和大面积修复
    - DDIM 适合简单场景和快速预览
    """)

# ==================== 启动 ====================
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False
    )
