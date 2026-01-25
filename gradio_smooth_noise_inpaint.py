"""
Gradio 交互式物体擦除和图像补全界面 (Smooth Noise Implementation)

功能：
1. 上传图像
2. 点击图像上的物体，YOLO自动识别并生成mask
3. 使用ControlNet HED进行图像补全
4. 显示补全结果
5. 支持平滑噪声过渡和可调节的噪声参数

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
from ldm.modules.diffusionmodules.util import noise_like
from pytorch_lightning import seed_everything
import time

# ==================== 全局配置 ====================
MODEL_CONFIG = './models/cldm_v15.yaml'
MODEL_WEIGHT = './models/control_sd15_hed.pth'
YOLO_MODEL = 'yolo11n-seg.pt'
IMAGE_SIZE = 512
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# ==================== 新增/自定义类 ====================


class SmoothDDIMSampler(DDIMSampler):
    def __init__(self, model, schedule="linear", **kwargs):
        super().__init__(model, schedule, **kwargs)
        self.mask_distance_map = None
        self.noise_coef = 1.0
        self.noise_decay = 1.0

    def set_smooth_params(self, mask_distance_map, noise_coef, noise_decay):
        self.mask_distance_map = mask_distance_map
        self.noise_coef = noise_coef
        self.noise_decay = noise_decay

    @torch.no_grad()
    def p_sample_ddim(self, x, c, t, index, repeat_noise=False, use_original_steps=False, quantize_denoised=False,
                      temperature=1., noise_dropout=0., score_corrector=None, corrector_kwargs=None,
                      unconditional_guidance_scale=1., unconditional_conditioning=None,
                      dynamic_threshold=None):
        b, *_, device = *x.shape, x.device

        if unconditional_conditioning is None or unconditional_guidance_scale == 1.:
            model_output = self.model.apply_model(x, t, c)
        else:
            model_t = self.model.apply_model(x, t, c)
            model_uncond = self.model.apply_model(x, t, unconditional_conditioning)
            model_output = model_uncond + unconditional_guidance_scale * (model_t - model_uncond)

        if self.model.parameterization == "v":
            e_t = self.model.predict_eps_from_z_and_v(x, t, model_output)
        else:
            e_t = model_output

        if score_corrector is not None:
            assert self.model.parameterization == "eps", 'not implemented'
            e_t = score_corrector.modify_score(self.model, e_t, x, t, c, **corrector_kwargs)

        alphas = self.model.alphas_cumprod if use_original_steps else self.ddim_alphas
        alphas_prev = self.model.alphas_cumprod_prev if use_original_steps else self.ddim_alphas_prev
        sqrt_one_minus_alphas = self.model.sqrt_one_minus_alphas_cumprod if use_original_steps else self.ddim_sqrt_one_minus_alphas
        sigmas = self.model.ddim_sigmas_for_original_num_steps if use_original_steps else self.ddim_sigmas
        # select parameters corresponding to the currently considered timestep
        a_t = torch.full((b, 1, 1, 1), alphas[index], device=device)
        a_prev = torch.full((b, 1, 1, 1), alphas_prev[index], device=device)
        sigma_t = torch.full((b, 1, 1, 1), sigmas[index], device=device)
        sqrt_one_minus_at = torch.full((b, 1, 1, 1), sqrt_one_minus_alphas[index], device=device)

        # current prediction for x_0
        if self.model.parameterization != "v":
            pred_x0 = (x - sqrt_one_minus_at * e_t) / a_t.sqrt()
        else:
            pred_x0 = self.model.predict_start_from_z_and_v(x, t, model_output)

        if quantize_denoised:
            pred_x0, _, *_ = self.model.first_stage_model.quantize(pred_x0)

        if dynamic_threshold is not None:
            raise NotImplementedError()

        # direction pointing to x_t
        dir_xt = (1. - a_prev - sigma_t**2).sqrt() * e_t

        # ==================== 修改部分：自定义噪声生成 ====================
        # 原代码: noise = sigma_t * noise_like(x.shape, device, repeat_noise) * temperature

        base_noise = noise_like(x.shape, device, repeat_noise)

        # 应用距离权重和平滑过渡
        if self.mask_distance_map is not None:
            # 将距离图调整到当前latent尺寸
            dist_map = torch.nn.functional.interpolate(
                self.mask_distance_map,
                size=x.shape[2:],
                mode='bilinear',
                align_corners=False
            )

            # 计算噪声权重: 距离越远，权重越大 (或者越小，取决于具体需求，这里假设距离越远保留原图权重越大 -> 噪声越小?)
            # 需求: "距离mask越远，保留原图的权重越大" -> 意味着在原图区域（mask=1），我们希望变化少一点？
            # 但是 DDIM 的 noise 是为了增加随机性。
            # 如果我们是在 mask 区域内 (mask=0), 我们需要生成。
            # 边界处平滑。

            # 假设 mask_distance_map 是从边界向外的距离 (或向内)。
            # 我们使用一个衰减函数
            # noise_weight = exp(-dist * decay) * coef

            noise_weight = torch.exp(-dist_map * self.noise_decay) * self.noise_coef

            # 确保在mask内部（需要生成的区域）有足够的噪声，或者保持标准噪声
            # 这里逻辑可能需要微调：如果是Inpainting，我们在mask区域外通常直接替换为原图latent。
            # 所以这个噪声主要影响的是mask区域内以及边界混合区。

            noise = sigma_t * base_noise * temperature * noise_weight
        else:
            noise = sigma_t * base_noise * temperature

        if noise_dropout > 0.:
            noise = torch.nn.functional.dropout(noise, p=noise_dropout)

        x_prev = a_prev.sqrt() * pred_x0 + dir_xt + noise
        return x_prev, pred_x0


# ==================== 加载模型 ====================
print("正在加载模型...")

# 加载 ControlNet
print("  加载 ControlNet HED 模型...")
controlnet_model = create_model(MODEL_CONFIG).cpu()
controlnet_model.load_state_dict(load_state_dict(MODEL_WEIGHT, location=DEVICE))
controlnet_model = controlnet_model.to(DEVICE)

# 使用自定义采样器
ddim_sampler = SmoothDDIMSampler(controlnet_model)
print("  ✅ ControlNet 加载完成 (使用 SmoothDDIMSampler)")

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


def compute_distance_map(mask):
    """
    计算距离变换图
    Args:
        mask: 二值掩码 (0, 1)，1为保留区域，0为去除区域（或者反过来，取决于逻辑）
              这里假设输入mask: 1=保留(背景), 0=修复(物体)
    Returns:
        dist_map: 归一化的距离图
    """
    # 确保 mask 是 uint8
    mask_uint8 = (mask * 255).astype(np.uint8)

    # 计算到最近的 0 像素（修复区域）的距离
    # 如果 mask 1=保留，0=修复。distTransform 计算到零点的距离。
    # 所以在保留区域内，dist 值随距离增加。
    dist_map = cv2.distanceTransform(mask_uint8, cv2.DIST_L2, 5)

    # 归一化到 0-1
    if dist_map.max() > 0:
        dist_map = dist_map / dist_map.max()

    return dist_map


def inpaint_with_controlnet(image, mask, prompt="high quality, detailed",
                            steps=50, cfg_scale=9.0, seed=42,
                            dilation_size=21, feather_size=41, blur_range=0,
                            two_stage=False, custom_hed=None,
                            noise_coef=1.0, noise_decay=1.0, eta=1.0):  # 新增参数
    """
    使用ControlNet HED进行图像修复 (支持平滑噪声)
    eta: 控制噪声量的参数，DDIM中 eta=0 为确定的，eta=1 为 DDPM
    """
    # 1. 转换图像到 [-1, 1]
    img_normalized = image.astype(np.float32) / 127.5 - 1.0

    # 2. 预处理：填充修复区域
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
        if custom_hed.ndim == 3:
            hed_map = cv2.cvtColor(custom_hed, cv2.COLOR_RGB2GRAY)
        else:
            hed_map = custom_hed
        if hed_map.shape[:2] != image.shape[:2]:
            hed_map = cv2.resize(hed_map, (image.shape[1], image.shape[0]))
        if hed_map.dtype != np.uint8:
            hed_map = (hed_map * 255).clip(0, 255).astype(np.uint8)
    else:
        print("  自动提取 HED 图")
        hed_map = extract_hed(img_for_detection)

    # 4. 创建羽化mask
    mask_invert = 1.0 - mask
    mask_invert_uint8 = (mask_invert * 255).astype(np.uint8)

    if dilation_size > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_size, dilation_size))
        mask_dilated = cv2.dilate(mask_invert_uint8, kernel, iterations=1)
    else:
        mask_dilated = mask_invert_uint8

    if feather_size > 0:
        if feather_size % 2 == 0:
            feather_size += 1
        mask_feathered = cv2.GaussianBlur(mask_dilated, (feather_size, feather_size), 0)
    else:
        mask_feathered = mask_dilated

    mask_smooth = 1.0 - (mask_feathered.astype(np.float32) / 255.0)

    # 计算距离图用于噪声控制
    # mask: 1=保留, 0=修复
    # 我们希望在边界处有噪声过渡，远离mask(即保留区域深处)保留原图权重更大
    dist_map = compute_distance_map(mask)

    # 将 numpy 距离图转换为 tensor 并存入 sampler
    dist_map_tensor = torch.from_numpy(dist_map).float().to(DEVICE).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
    ddim_sampler.set_smooth_params(dist_map_tensor, noise_coef, noise_decay)

    # 4.5 使用羽化后的mask过滤HED控制图
    if custom_hed is not None:
        print("  💡 使用完整的自定义 HED（不进行 mask 过滤）")
        if hed_map.ndim == 2:
            hed_control_base = np.stack([hed_map] * 3, axis=-1).astype(np.float32) / 255.0
        else:
            hed_control_base = hed_map.astype(np.float32) / 255.0
        hed_filtered = hed_map
    else:
        if hed_map.ndim == 2:
            hed_filtered = (hed_map.astype(np.float32) / 255.0) * mask_smooth
            hed_filtered = (hed_filtered * 255).astype(np.uint8)
            hed_control_base = np.stack([hed_filtered] * 3, axis=-1).astype(np.float32) / 255.0
        else:
            mask_3ch = np.stack([mask_smooth, mask_smooth, mask_smooth], axis=-1)
            hed_filtered = (hed_map.astype(np.float32) / 255.0) * mask_3ch
            hed_control_base = (hed_filtered * 255).astype(np.uint8).astype(np.float32) / 255.0

    # 5. 转换为张量
    img_tensor = torch.from_numpy(img_normalized).float().to(DEVICE)
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

    mask_tensor = torch.from_numpy(mask).float().to(DEVICE)
    mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)

    control_tensor = torch.from_numpy(hed_control_base).float().to(DEVICE)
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

    cond = {
        "c_concat": [control_tensor],
        "c_crossattn": [text_embedding]
    }
    un_cond = {
        "c_concat": [control_tensor],
        "c_crossattn": [unconditional_embedding]
    }

    # 8. DDIM采样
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
            eta=eta  # 使用传入的 eta
        )

        x_samples = controlnet_model.decode_first_stage(samples)

    # 9. 转换回图像
    result = x_samples.cpu().numpy()[0]
    result = np.transpose(result, (1, 2, 0))
    result = ((result + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

    # 10. 可选的虚化处理
    if blur_range > 0:
        mask_invert_blur = (1.0 - mask * 255).astype(np.uint8)
        blur_kernel_size = blur_range * 2 + 1
        blur_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (blur_kernel_size, blur_kernel_size))
        blur_mask_dilated = cv2.dilate(mask_invert_blur, blur_kernel, iterations=1)

        blur_feather_size = blur_range + 10
        if blur_feather_size % 2 == 0:
            blur_feather_size += 1
        blur_mask_feathered = cv2.GaussianBlur(blur_mask_dilated, (blur_feather_size, blur_feather_size), 0)
        blur_mask_smooth = blur_mask_feathered.astype(np.float32) / 255.0

        blur_kernel_size_img = blur_range // 2 * 2 + 1
        if blur_kernel_size_img < 3:
            blur_kernel_size_img = 3
        result_blurred = cv2.GaussianBlur(result, (blur_kernel_size_img, blur_kernel_size_img), 0)

        blur_mask_3ch = np.stack([blur_mask_smooth, blur_mask_smooth, blur_mask_smooth], axis=-1)
        result = (result_blurred * blur_mask_3ch + result * (1.0 - blur_mask_3ch)).astype(np.uint8)

    return result, hed_filtered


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
    """处理上传的图像"""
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
    """处理物体检测"""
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
    """处理点击事件"""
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

    for i, mask in enumerate(masks):
        if mask[y, x] > 0.5:
            clicked_mask = mask
            clicked_idx = i
            break

    if clicked_mask is None:
        return app_state.annotated_image, None, f"点击位置 ({x}, {y}) 没有检测到物体"

    binary_mask = (clicked_mask > 0.5).astype(np.uint8)
    app_state.current_mask = binary_mask

    vis_img = app_state.resized_image.copy()
    mask_colored = np.zeros_like(vis_img)
    mask_colored[:, :, 0] = 255
    mask_3ch = np.stack([binary_mask, binary_mask, binary_mask], axis=-1)
    vis_img = cv2.addWeighted(vis_img, 0.7, mask_colored * mask_3ch, 0.3, 0)

    class_name = yolo_model.names[int(classes[clicked_idx])]
    confidence = confs[clicked_idx]
    info = f"✅ 已选择: {class_name} (置信度: {confidence:.2f})\n\n点击'开始修复'按钮"

    return vis_img, None, info


def process_inpaint(prompt, steps, cfg_scale, seed, dilation_size, feather_size, blur_range, two_stage,
                    use_custom_hed, custom_hed_image, noise_coef, noise_decay, eta):
    """处理图像修复"""
    if app_state.resized_image is None:
        return None, None, "请先上传图像"

    if app_state.current_mask is None:
        return None, None, "请先点击物体以生成mask"

    mask_for_inpaint = 1 - app_state.current_mask

    custom_hed = None
    if use_custom_hed and custom_hed_image is not None:
        custom_hed = custom_hed_image
        print("✨ 使用用户上传的自定义 HED 图")

    start_time = time.time()
    result, control_map = inpaint_with_controlnet(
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
        noise_coef=noise_coef,
        noise_decay=noise_decay,
        eta=eta
    )
    elapsed = time.time() - start_time

    info = f"✅ 修复完成！\n耗时: {elapsed:.2f} 秒\n步数: {steps}\nNoise Coef: {noise_coef}\nNoise Decay: {noise_decay}\nEta: {eta}"
    if blur_range > 0:
        info += f"\n虚化: {blur_range}"

    return result, control_map, info


def reset_state():
    """重置状态"""
    app_state.original_image = None
    app_state.resized_image = None
    app_state.current_mask = None
    app_state.transform_info = None
    app_state.detection_results = None
    app_state.annotated_image = None

    return None, None, None, "已重置，请上传新图像"


# ==================== 创建 Gradio 界面 ====================
with gr.Blocks(title="ControlNet 物体擦除与修复 (Smooth Noise)") as demo:
    gr.Markdown("""
    # 🎨 ControlNet 物体擦除与图像补全 (Smooth Noise Edition)
    
    **特点：**
    - 新增平滑噪声过渡，使Mask边界融合更自然
    - 可调节噪声系数和衰减强度
    """)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1️⃣ 上传图像")
            input_image = gr.Image(label="上传图像", type="numpy", sources=["upload"], interactive=True)

            gr.Markdown("### 2️⃣ 检测物体")
            conf_threshold = gr.Slider(label="检测颗粒度", minimum=0.1, maximum=0.9, value=0.25, step=0.05)
            detect_btn = gr.Button("🔍 检测物体", variant="primary", size="lg")

            gr.Markdown("### 3️⃣ 点击要擦除的物体")
            click_image = gr.Image(label="点击绿框内的物体", type="numpy", interactive=True)

            gr.Markdown("### 4️⃣ 修复参数")
            prompt = gr.Textbox(label="文本提示", value="high quality, detailed, natural")

            with gr.Row():
                steps = gr.Slider(label="采样步数", minimum=20, maximum=100, value=50, step=1)
                cfg_scale = gr.Slider(label="CFG Scale", minimum=1.0, maximum=20.0, value=9.0, step=0.5)

            seed = gr.Number(label="随机种子", value=42, precision=0)

            # 新增噪声参数
            gr.Markdown("### 5️⃣ 噪声与平滑控制 (New)")
            with gr.Row():
                noise_coef = gr.Slider(label="噪声系数", minimum=0.0, maximum=5.0, value=1.0, step=0.1, info="调整噪声的整体幅度")
                noise_decay = gr.Slider(label="噪声衰减强度", minimum=0.1, maximum=10.0, value=1.0, step=0.1, info="距离Mask越远，噪声衰减越快")
                eta = gr.Slider(label="Eta (噪声量)", minimum=0.0, maximum=1.0, value=1.0, step=0.1, info="0=确定性采样, 1=完全随机噪声")

            gr.Markdown("### 6️⃣ 边缘处理")
            with gr.Row():
                dilation_size = gr.Slider(label="膨胀大小", minimum=0, maximum=51, value=21, step=2)
                feather_size = gr.Slider(label="羽化强度", minimum=0, maximum=101, value=41, step=2)

            with gr.Row():
                blur_range = gr.Slider(label="虚化范围", minimum=0, maximum=50, value=0, step=5)
                two_stage = gr.Checkbox(label="两阶段补全", value=False)

            use_custom_hed = gr.Checkbox(label="使用自定义 HED 图", value=False)
            custom_hed_upload = gr.Image(label="上传自定义 HED 图", type="numpy", interactive=True, visible=False)

            inpaint_btn = gr.Button("🚀 开始修复", variant="primary", size="lg")
            reset_btn = gr.Button("🔄 重置", variant="secondary")

        with gr.Column(scale=1):
            gr.Markdown("### 📊 结果")
            output_image = gr.Image(label="修复结果", type="numpy")
            control_image = gr.Image(label="HED控制图", type="numpy")
            status_text = gr.Textbox(label="状态", value="请上传图像开始", lines=8)

    # 事件绑定
    input_image.upload(fn=process_upload, inputs=[input_image], outputs=[click_image, output_image, status_text])
    detect_btn.click(fn=process_detect, inputs=[conf_threshold], outputs=[click_image, output_image, status_text])
    click_image.select(fn=process_click, inputs=None, outputs=[click_image, output_image, status_text])

    use_custom_hed.change(fn=lambda x: gr.update(visible=x), inputs=[use_custom_hed], outputs=[custom_hed_upload])

    inpaint_btn.click(
        fn=process_inpaint,
        inputs=[prompt, steps, cfg_scale, seed, dilation_size, feather_size, blur_range, two_stage,
                use_custom_hed, custom_hed_upload, noise_coef, noise_decay, eta],
        outputs=[output_image, control_image, status_text]
    )

    reset_btn.click(fn=reset_state, inputs=[], outputs=[input_image, click_image, output_image, status_text])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
