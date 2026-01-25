"""
物体提取与 HED 边缘图生成工具

功能：
1. 使用 YOLO 检测物体
2. 选择要保留的物体
3. 生成物体区域的 HED 边缘图（可选膨胀区域）
4. 输出可用于拼接的图像（物体+HED）

输出：
- 物体裁切图（带透明背景）
- HED 边缘图（物体+膨胀区域）
- 合并预览图
"""

from annotator.hed_opencv import HEDDetector
import cv2
import numpy as np
import gradio as gr
from PIL import Image
import torch
from ultralytics import YOLO

# ==================== 配置 ====================
IMAGE_SIZE = 512
YOLO_MODEL_PATH = "yolo11n-seg.pt"

# ==================== 加载模型 ====================
print("正在加载 YOLO 模型...")
yolo_model = YOLO(YOLO_MODEL_PATH)
print(f"✅ YOLO 模型加载完成: {YOLO_MODEL_PATH}")

# HED 边缘检测
print("正在加载 HED 模型...")
hed_detector = HEDDetector()
print("✅ HED 模型加载完成")


# ==================== 应用状态 ====================
class AppState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.original_image = None      # 原始上传图像
        self.resized_image = None       # 缩放后的图像
        self.detection_results = None   # YOLO 检测结果
        self.annotated_image = None     # 标注后的图像
        self.selected_objects = []      # 选中的物体列表 [(mask, name, conf), ...]
        self.combined_mask = None       # 合并后的物体 mask


app_state = AppState()


# ==================== 工具函数 ====================

def resize_image_keep_aspect(img, target_size=512):
    """等比例缩放图像到目标尺寸"""
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 创建正方形画布（白色背景）
    canvas = np.ones((target_size, target_size, 3), dtype=np.uint8) * 255
    y_offset = (target_size - new_h) // 2
    x_offset = (target_size - new_w) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    return canvas


def extract_hed(img_uint8, strength=1.0, threshold=0):
    """
    提取 HED 边缘
    
    Args:
        img_uint8: 输入图像
        strength: HED 强度 (0.5-2.0)，>1 增强边缘，<1 减弱边缘
        threshold: 边缘阈值 (0-255)，低于此值的边缘将被过滤掉
    
    Returns:
        detected: HED 边缘图
    """
    detected = hed_detector(img_uint8)
    
    # 应用强度调整
    if strength != 1.0:
        detected = cv2.convertScaleAbs(detected, alpha=strength, beta=0)
    
    # 应用阈值过滤
    if threshold > 0:
        detected[detected < threshold] = 0
    
    return detected


def extract_edges(img, method="HED", canny_low=50, canny_high=150, 
                   hed_strength=1.0, hed_threshold=0):
    """
    提取边缘图

    Args:
        img: 输入图像 (BGR, uint8)
        method: 边缘检测方法 - "HED", "Canny", "Sobel", "Laplacian", "HED+Canny"
        canny_low: Canny 低阈值
        canny_high: Canny 高阈值
        hed_strength: HED 强度 (0.5-2.0)
        hed_threshold: HED 边缘阈值 (0-255)

    Returns:
        edge_map: 边缘图 (灰度, uint8)
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img

    if method == "HED":
        return extract_hed(img, strength=hed_strength, threshold=hed_threshold)

    elif method == "Canny":
        return cv2.Canny(gray, canny_low, canny_high)

    elif method == "Canny（细节丰富）":
        return cv2.Canny(gray, 30, 100)

    elif method == "Canny（仅强边缘）":
        return cv2.Canny(gray, 100, 200)

    elif method == "Sobel":
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        sobel = np.sqrt(sobelx**2 + sobely**2)
        return np.uint8(sobel / sobel.max() * 255) if sobel.max() > 0 else np.zeros_like(gray)

    elif method == "Laplacian":
        laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
        laplacian_abs = np.abs(laplacian)
        return np.uint8(laplacian_abs / laplacian_abs.max() * 255) if laplacian_abs.max() > 0 else np.zeros_like(gray)

    elif method == "HED+Canny":
        hed = extract_hed(img, strength=hed_strength, threshold=hed_threshold)
        canny = cv2.Canny(gray, canny_low, canny_high)
        return cv2.max(hed, canny)

    elif method == "HED（增强）":
        hed = extract_hed(img, strength=hed_strength * 1.5, threshold=hed_threshold)
        return hed

    elif method == "HED（简化）":
        hed = extract_hed(img, strength=hed_strength, threshold=0)
        threshold_val = max(hed_threshold, 127)
        _, hed_simple = cv2.threshold(hed, threshold_val, 255, cv2.THRESH_BINARY)
        return hed_simple

    else:
        return extract_hed(img, strength=hed_strength, threshold=hed_threshold)


def detect_objects(image, conf_threshold=0.25):
    """使用 YOLO 检测物体"""
    h, w = image.shape[:2]

    results = yolo_model(image, conf=conf_threshold, verbose=False)

    if len(results) == 0 or results[0].masks is None:
        return None, image, "未检测到任何物体"

    masks = results[0].masks.data.cpu().numpy()
    boxes = results[0].boxes.xyxy.cpu().numpy()
    classes = results[0].boxes.cls.cpu().numpy()
    confs = results[0].boxes.conf.cpu().numpy()

    # 缩放 mask 到原图尺寸
    masks_resized = []
    for mask in masks:
        mask_binary = (mask > 0.5).astype(np.float32)
        mask_resized = cv2.resize(mask_binary, (w, h), interpolation=cv2.INTER_NEAREST)
        masks_resized.append(mask_resized)

    detection_results = {
        'masks': masks_resized,
        'boxes': boxes,
        'classes': classes,
        'confs': confs
    }

    # 绘制边界框
    annotated = image.copy()
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        class_name = yolo_model.names[int(classes[i])]
        conf = confs[i]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{class_name} {conf:.2f}"
        cv2.putText(annotated, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    info = f"检测到 {len(masks)} 个物体，点击选择要保留的物体"
    return detection_results, annotated, info


def _update_combined_mask():
    """更新合并的 mask"""
    if len(app_state.selected_objects) == 0:
        app_state.combined_mask = None
        return

    combined = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    for mask, name, conf in app_state.selected_objects:
        combined = np.maximum(combined, mask.astype(np.float32))
    app_state.combined_mask = combined


def _create_selection_visualization():
    """创建选中物体的可视化"""
    if app_state.resized_image is None:
        return None

    vis_img = app_state.resized_image.copy()

    for i, (mask, name, conf) in enumerate(app_state.selected_objects):
        # 蓝色覆盖层表示选中的物体
        color = (0, 100, 255)  # 橙色
        mask_3ch = np.stack([mask, mask, mask], axis=-1)
        mask_colored = np.zeros_like(vis_img)
        mask_colored[:] = color
        vis_img[mask > 0.5] = (vis_img[mask > 0.5] * 0.5 + mask_colored[mask > 0.5] * 0.5).astype(np.uint8)

    return vis_img


def _get_selection_info():
    """获取选择状态信息"""
    if len(app_state.selected_objects) == 0:
        return "未选择任何物体"

    names = [obj[1] for obj in app_state.selected_objects]
    return f"已选择 {len(names)} 个物体: {', '.join(names)}"


# ==================== 事件处理函数 ====================

def process_upload(image):
    """处理图像上传"""
    app_state.reset()

    if image is None:
        return None, None, "请上传图像"

    if isinstance(image, Image.Image):
        image = np.array(image)

    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)

    app_state.original_image = image
    app_state.resized_image = resize_image_keep_aspect(image, IMAGE_SIZE)

    return app_state.resized_image, None, f"图像已加载 ({image.shape[1]}x{image.shape[0]} → {IMAGE_SIZE}x{IMAGE_SIZE})"


def process_detect(conf_threshold=0.25):
    """检测物体"""
    if app_state.resized_image is None:
        return None, "请先上传图像"

    app_state.selected_objects = []
    app_state.combined_mask = None

    detection_results, annotated, info = detect_objects(
        app_state.resized_image, conf_threshold
    )

    app_state.detection_results = detection_results
    app_state.annotated_image = annotated

    return annotated, info


def process_click(evt: gr.SelectData):
    """处理点击选择物体"""
    if app_state.detection_results is None:
        return app_state.resized_image, "请先检测物体"

    x, y = evt.index
    masks = app_state.detection_results['masks']
    classes = app_state.detection_results['classes']
    confs = app_state.detection_results['confs']

    # 按面积从小到大遍历，优先选择小物体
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
        return _create_selection_visualization() or app_state.annotated_image, _get_selection_info()

    class_name = yolo_model.names[int(classes[clicked_idx])]
    confidence = confs[clicked_idx]
    binary_mask = (clicked_mask > 0.5).astype(np.uint8)

    # 检查是否已选中，是则取消
    for i, (sel_mask, sel_name, sel_conf) in enumerate(app_state.selected_objects):
        if np.array_equal(sel_mask, binary_mask):
            app_state.selected_objects.pop(i)
            _update_combined_mask()
            return _create_selection_visualization() or app_state.annotated_image, f"❌ 已取消: {class_name}\n" + _get_selection_info()

    # 添加到选中列表
    app_state.selected_objects.append((binary_mask, class_name, confidence))
    _update_combined_mask()

    return _create_selection_visualization(), f"✅ 已选中: {class_name}\n" + _get_selection_info()


def clear_selection():
    """清除选择"""
    app_state.selected_objects = []
    app_state.combined_mask = None

    if app_state.annotated_image is not None:
        return app_state.annotated_image, "已清除选择，请重新点击选择物体"
    return app_state.resized_image, "已清除选择"


def process_extract(dilate_size, output_mode, edge_method, use_custom_hed, custom_hed_image,
                    canny_low, canny_high, hed_strength, hed_threshold):
    """
    提取物体和 HED 边缘图

    Args:
        dilate_size: 膨胀区域大小（像素）
        output_mode: 输出模式 - "物体+HED" / "仅物体" / "仅HED"
        edge_method: 边缘检测方法
        use_custom_hed: 是否使用自定义 HED
        custom_hed_image: 自定义 HED 图像
        canny_low: Canny 低阈值
        canny_high: Canny 高阈值
        hed_strength: HED 强度 (0.5-2.0)
        hed_threshold: HED 边缘阈值 (0-255)

    Returns:
        object_image: 物体图（透明背景）
        hed_image: HED 边缘图
        combined_preview: 合并预览
        status: 状态信息
    """
    if app_state.resized_image is None:
        return None, None, None, None, "请先上传图像"

    if app_state.combined_mask is None:
        return None, None, None, None, "请先选择要保留的物体"

    img = app_state.resized_image
    object_mask = app_state.combined_mask.astype(np.float32)

    # 1. 膨胀 mask（用于 HED 提取区域）
    dilate_size = int(dilate_size)
    if dilate_size > 0:
        kernel_size = dilate_size * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask_uint8 = (object_mask * 255).astype(np.uint8)
        dilated_mask = cv2.dilate(mask_uint8, kernel, iterations=1)
        hed_region_mask = dilated_mask.astype(np.float32) / 255.0
    else:
        hed_region_mask = object_mask.copy()

    # 2. 提取边缘图（灰度）
    if use_custom_hed and custom_hed_image is not None:
        # 使用自定义 HED 图像
        if isinstance(custom_hed_image, Image.Image):
            custom_hed_image = np.array(custom_hed_image)
        # 转换为灰度
        if len(custom_hed_image.shape) == 3:
            hed_gray = cv2.cvtColor(custom_hed_image, cv2.COLOR_RGB2GRAY)
        else:
            hed_gray = custom_hed_image
        # 调整大小到 IMAGE_SIZE
        hed_gray = cv2.resize(hed_gray, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        edge_info = "自定义 HED"
    else:
        # 使用选择的边缘检测方法
        hed_gray = extract_edges(img, method=edge_method, canny_low=int(canny_low), canny_high=int(canny_high),
                                  hed_strength=float(hed_strength), hed_threshold=int(hed_threshold))
        edge_info = f"{edge_method} (强度={hed_strength:.1f}, 阈值={int(hed_threshold)})"
    # 转换为 RGB（白色边缘，黑色背景）
    hed_full = cv2.cvtColor(hed_gray, cv2.COLOR_GRAY2RGB)

    # 3. 计算裁剪边界框（基于膨胀后的 mask，确保 HED 区域完整）
    hed_mask_binary = (hed_region_mask > 0.5).astype(np.uint8)
    coords = cv2.findNonZero(hed_mask_binary)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        # 添加少量边距
        padding = 5
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(IMAGE_SIZE, x + w + padding)
        y2 = min(IMAGE_SIZE, y + h + padding)
    else:
        x1, y1, x2, y2 = 0, 0, IMAGE_SIZE, IMAGE_SIZE

    # 4. 创建物体图（RGBA，透明背景）- 裁剪版
    object_rgba_full = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 4), dtype=np.uint8)
    object_rgba_full[:, :, :3] = img
    object_rgba_full[:, :, 3] = (object_mask * 255).astype(np.uint8)
    # 裁剪到边界框
    object_rgba = object_rgba_full[y1:y2, x1:x2].copy()

    # 5. 创建 HED 图（仅保留膨胀区域）
    hed_region_mask_3ch = np.stack([hed_region_mask, hed_region_mask, hed_region_mask], axis=-1)
    hed_masked = (hed_full * hed_region_mask_3ch).astype(np.uint8)

    # 6. 创建 HED 图（RGBA，透明背景）- 裁剪版
    hed_rgba_full = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 4), dtype=np.uint8)
    hed_rgba_full[:, :, :3] = hed_masked
    hed_rgba_full[:, :, 3] = (hed_region_mask * 255).astype(np.uint8)
    # 裁剪到边界框
    hed_rgba = hed_rgba_full[y1:y2, x1:x2].copy()

    # 7. 创建合并预览（物体 + HED 边缘叠加）
    preview = img.copy()
    # 在物体外部区域显示灰色
    outside_mask = 1 - object_mask
    preview = (preview * object_mask[:, :, np.newaxis] +
               np.ones_like(preview) * 200 * outside_mask[:, :, np.newaxis]).astype(np.uint8)
    # 叠加 HED 边缘（红色）
    hed_edges = hed_gray > 30
    preview[hed_edges] = [255, 100, 100]  # 红色边缘

    # 8. 创建膨胀区域可视化
    dilate_vis = img.copy()
    # 物体区域 - 橙色
    dilate_vis[object_mask > 0.5] = (dilate_vis[object_mask > 0.5] * 0.5 +
                                     np.array([255, 150, 50]) * 0.5).astype(np.uint8)
    # 膨胀区域（不含物体）- 绿色
    dilate_only = (hed_region_mask > 0.5) & (object_mask <= 0.5)
    dilate_vis[dilate_only] = (dilate_vis[dilate_only] * 0.5 +
                               np.array([50, 255, 50]) * 0.5).astype(np.uint8)
    # 绘制裁剪框
    cv2.rectangle(dilate_vis, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # 统计信息
    obj_area = np.sum(object_mask > 0.5)
    hed_area = np.sum(hed_region_mask > 0.5)
    names = [obj[1] for obj in app_state.selected_objects]
    crop_w, crop_h = x2 - x1, y2 - y1

    status = f"""✅ 提取完成！

📦 选中物体: {', '.join(names)}
📐 物体区域: {obj_area} 像素
🔄 边缘提取区域: {hed_area} 像素（膨胀 {dilate_size}px）
🎨 边缘检测方法: {edge_info}
✂️ 裁剪尺寸: {crop_w} x {crop_h} 像素

💡 提示：
- 物体图：已裁剪，透明背景，可直接用于拼接
- 边缘图：已裁剪，包含物体及膨胀区域的边缘
- 红色框：裁剪范围
"""

    return object_rgba, hed_rgba, preview, dilate_vis, status


def reset_state():
    """重置状态"""
    app_state.reset()
    return None, None, None, None, None, None, "已重置，请上传新图像"


# ==================== Gradio 界面 ====================

with gr.Blocks(
    title="物体提取与 HED 边缘图工具",
    theme=gr.themes.Soft(
        primary_hue="orange",
        secondary_hue="blue"
    )
) as demo:

    gr.Markdown("""
    # 🎯 物体提取与 HED 边缘图工具
    
    **功能说明**：
    1. 上传图像 → 检测物体 → 点击选择要保留的物体
    2. 设置膨胀区域大小（HED 提取范围）
    3. 生成物体图（透明背景）和 HED 边缘图
    4. 用于拼接或其他后续处理
    
    ---
    """)

    with gr.Row():
        # ========== 左侧列：输入和参数 ==========
        with gr.Column(scale=1):
            gr.Markdown("### 1️⃣ 上传图像")
            input_image = gr.Image(
                label="上传图像",
                type="numpy",
                sources=["upload", "clipboard"]
            )

            gr.Markdown("### 2️⃣ 检测物体")
            with gr.Row():
                conf_threshold = gr.Slider(
                    label="检测置信度",
                    minimum=0.1,
                    maximum=0.9,
                    value=0.25,
                    step=0.05
                )
                detect_btn = gr.Button("🔍 检测物体", variant="primary")

            gr.Markdown("### 3️⃣ 选择物体")
            click_image = gr.Image(
                label="点击选择物体（橙色=已选中）",
                type="numpy",
                interactive=True
            )
            clear_btn = gr.Button("🗑️ 清除选择", variant="secondary")

            gr.Markdown("### 4️⃣ 提取参数")
            dilate_size = gr.Slider(
                label="边缘膨胀区域",
                minimum=0,
                maximum=100,
                value=20,
                step=5,
                info="物体周围额外提取边缘的区域（像素）"
            )

            output_mode = gr.Radio(
                label="输出模式",
                choices=["物体+HED", "仅物体", "仅HED"],
                value="物体+HED"
            )

            # ---------- 边缘检测方法 ----------
            gr.Markdown("### 5️⃣ 边缘检测")

            # 自定义 HED 优先显示
            with gr.Row():
                use_custom_hed = gr.Checkbox(
                    label="✨ 使用自定义边缘图",
                    value=False,
                    scale=1
                )

            custom_hed_image = gr.Image(
                label="📤 上传自定义边缘图（勾选上方选项后生效）",
                type="numpy",
                sources=["upload", "clipboard"],
                height=150
            )

            gr.Markdown("---")
            gr.Markdown("**或选择自动检测方法：**")

            edge_method = gr.Dropdown(
                label="检测方法",
                choices=[
                    "HED",
                    "HED（增强）",
                    "HED（简化）",
                    "HED+Canny",
                    "Canny",
                    "Canny（细节丰富）",
                    "Canny（仅强边缘）",
                    "Sobel",
                    "Laplacian"
                ],
                value="HED",
                info="不勾选自定义时使用"
            )

            with gr.Accordion("HED 参数设置", open=True):
                hed_strength = gr.Slider(
                    label="HED 强度",
                    minimum=0.3,
                    maximum=3.0,
                    value=1.0,
                    step=0.1,
                    info=">1 增强边缘，<1 减弱边缘"
                )
                hed_threshold = gr.Slider(
                    label="HED 阈值",
                    minimum=0,
                    maximum=200,
                    value=0,
                    step=5,
                    info="低于此值的弱边缘将被过滤掉"
                )

            with gr.Accordion("Canny 阈值设置", open=False):
                canny_low = gr.Slider(
                    label="低阈值",
                    minimum=10,
                    maximum=150,
                    value=50,
                    step=10
                )
                canny_high = gr.Slider(
                    label="高阈值",
                    minimum=50,
                    maximum=300,
                    value=150,
                    step=10
                )

            extract_btn = gr.Button("🚀 提取", variant="primary", size="lg")
            reset_btn = gr.Button("🔄 重置", variant="secondary")

        # ========== 右侧列：输出 ==========
        with gr.Column(scale=1):
            gr.Markdown("### 📊 提取结果")

            with gr.Row():
                object_image = gr.Image(
                    label="物体图（透明背景）",
                    type="numpy"
                )
                hed_image = gr.Image(
                    label="HED 边缘图",
                    type="numpy"
                )

            with gr.Row():
                preview_image = gr.Image(
                    label="合并预览（物体+边缘）",
                    type="numpy"
                )
                dilate_vis_image = gr.Image(
                    label="区域可视化（橙=物体，绿=膨胀区）",
                    type="numpy"
                )

            status_text = gr.Textbox(
                label="状态信息",
                lines=8,
                interactive=False
            )

    # ========== 事件绑定 ==========

    # 上传图像
    input_image.upload(
        fn=process_upload,
        inputs=[input_image],
        outputs=[click_image, object_image, status_text]
    )

    # 检测物体
    detect_btn.click(
        fn=process_detect,
        inputs=[conf_threshold],
        outputs=[click_image, status_text]
    )

    # 点击选择物体
    click_image.select(
        fn=process_click,
        inputs=[],
        outputs=[click_image, status_text]
    )

    # 清除选择
    clear_btn.click(
        fn=clear_selection,
        inputs=[],
        outputs=[click_image, status_text]
    )

    # 提取
    extract_btn.click(
        fn=process_extract,
        inputs=[dilate_size, output_mode, edge_method, use_custom_hed, custom_hed_image,
                canny_low, canny_high, hed_strength, hed_threshold],
        outputs=[object_image, hed_image, preview_image, dilate_vis_image, status_text]
    )

    # 重置
    reset_btn.click(
        fn=reset_state,
        inputs=[],
        outputs=[input_image, click_image, object_image, hed_image,
                 preview_image, dilate_vis_image, status_text]
    )

    # ========== 底部说明 ==========
    gr.Markdown("""
    ---
    ## 📐 参数说明
    
    | 参数 | 说明 | 推荐值 |
    |------|------|--------|
    | **检测置信度** | YOLO 检测阈值，越低检测越多 | 0.25 |
    | **边缘膨胀区域** | 物体周围额外提取边缘的范围 | 10-30px |
    | **Canny 阈值** | 仅用于 Canny 和 HED+Canny 方法 | 低50/高150 |
    
    ## 🎨 边缘检测方法对比
    
    | 方法 | 特点 | 适用场景 |
    |------|------|----------|
    | **HED** | 深度学习，边缘柔和 | 通用，质量最佳 |
    | **HED（增强）** | HED 增强版，边缘更明显 | 需要强边缘 |
    | **HED（简化）** | HED 二值化，线条清晰 | 简洁风格 |
    | **HED+Canny** | 混合，细节丰富 | 需要更多细节 |
    | **Canny** | 传统方法，可调阈值 | 快速处理 |
    | **Sobel** | 梯度检测 | 粗边缘 |
    | **Laplacian** | 二阶导数 | 边缘检测 |
    
    ## 💡 使用场景
    
    1. **拼接素材准备**：提取物体和周围边缘，用于拼接到其他图像
    2. **ControlNet 条件图**：生成局部边缘图作为 ControlNet 输入
    3. **物体分离**：将物体从背景中分离出来
    
    ## 🎨 输出说明
    
    - **物体图**：RGBA 格式，已裁剪，物体外部透明
    - **边缘图**：RGBA 格式，已裁剪，包含物体及膨胀区域的边缘
    - **合并预览**：物体 + 红色边缘叠加
    - **区域可视化**：橙色=物体区域，绿色=膨胀区域，红框=裁剪范围
    """)


# ==================== 启动 ====================
if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7866,
        share=False
    )
