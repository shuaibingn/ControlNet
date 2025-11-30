# HED OpenCV 实现总结

## 📦 新增文件

本次实现基于 OpenCV 官方教程，创建了独立的 HED 边缘检测模块：

### 1. `annotator/hed_opencv.py`
**完整的 HED 检测器实现**

#### 核心类

**`CropLayer`** - 自定义裁剪层
- OpenCV DNN 需要的自定义层实现
- 处理 HED 网络中的 Crop 操作
- 实现 `getMemoryShapes()` 和 `forward()` 方法

**`HEDDetector`** - HED 边缘检测器主类
```python
detector = HEDDetector(model_dir="annotator/hed")
edge_map = detector(image)  # 返回 uint8 灰度边缘图
```

**主要方法:**
- `__init__(model_dir)` - 初始化并加载 Caffe 模型
- `__call__(image)` - 执行边缘检测（返回 0-255 灰度图）
- `detect(image, threshold)` - 可选二值化的边缘检测

**便捷函数:**
```python
from annotator.hed_opencv import apply_hed
edges = apply_hed(image)
```

#### 技术细节

1. **模型加载**
   ```python
   protoPath = "deploy.prototxt"
   modelPath = "hed_pretrained_bsds.caffemodel"
   net = cv2.dnn.readNetFromCaffe(protoPath, modelPath)
   cv2.dnn_registerLayer("Crop", CropLayer)
   ```

2. **图像预处理**
   ```python
   blob = cv2.dnn.blobFromImage(
       image, 
       scalefactor=1.0, 
       size=(W, H),
       mean=(104.00698793, 116.66876762, 122.67891434),  # ImageNet 均值
       swapRB=False,  # 保持 BGR
       crop=False
   )
   ```

3. **推理与后处理**
   ```python
   net.setInput(blob)
   hed = net.forward()
   hed = hed[0, 0]  # 提取 (1,1,H,W) -> (H,W)
   hed = (255 * hed).astype("uint8")  # 归一化到 [0,255]
   ```

### 2. `HED_DETECTOR_USAGE.md`
**详细使用文档**

包含内容：
- ✅ HED vs Canny 对比表
- ✅ 快速开始教程
- ✅ 完整 API 参考
- ✅ 使用技巧（边缘增强、后处理、融合等）
- ✅ 集成示例（inpaint_simple.py、Gradio）
- ✅ 性能对比数据

### 3. `test_hed_detector.bat`
**Windows 快速测试脚本**

```batch
# 使用默认测试图像
test_hed_detector.bat

# 测试自定义图像
test_hed_detector.bat my_image.jpg
```

## 🎯 核心优势

### 1. 端到端边缘检测
```python
# 传统 Canny（需要多步预处理）
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
edges = cv2.Canny(blurred, 30, 150)  # 需要调整阈值

# HED（一步到位）
detector = HEDDetector()
edges = detector(image)  # 无需调整参数
```

### 2. 更好的边界保留

| 特性 | Canny | HED |
|------|-------|-----|
| 边缘连续性 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 物体轮廓 | 容易断裂 | 完整连续 |
| 细节保留 | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 噪声抑制 | ⭐⭐⭐ | ⭐⭐⭐⭐ |

### 3. 无需参数调整
- **Canny**: 需要手动调整 `low_threshold`、`high_threshold`
- **HED**: 端到端学习，无需参数调整

### 4. 光照鲁棒性
- **Canny**: 对光照变化敏感
- **HED**: 在训练集中学习了光照不变性

## 📊 使用场景

### ✅ 推荐使用 HED

1. **图像修复/Inpainting**
   - 作为 ControlNet 的控制条件
   - 需要完整的物体边界信息

2. **物体轮廓提取**
   - 需要连续、清晰的轮廓
   - 不想手动调参数

3. **多样化光照条件**
   - 室内/室外混合场景
   - 强光/弱光变化

### ⚠️ 不推荐使用 HED

1. **实时应用**
   - HED 较慢（~200ms vs Canny ~5ms）
   - 考虑使用 Canny 或降低分辨率

2. **资源受限设备**
   - 嵌入式设备、移动端
   - HED 需要较大内存

3. **简单边缘检测任务**
   - 只需要基本边缘信息
   - Canny 已经足够

## 🔄 集成到现有项目

### 替换 `inpaint_simple.py` 中的 HED

**旧代码:**
```python
from annotator.hed import HEDdetector
apply_hed = HEDdetector()
hed = apply_hed(img_uint8)
```

**新代码（兼容）:**
```python
from annotator.hed_opencv import HEDDetector
detector = HEDDetector()
hed = detector(img_uint8)
```

### 在 `gradio_object_removal.py` 中使用

```python
from annotator.hed_opencv import HEDDetector

# 全局初始化（避免重复加载）
hed_detector = HEDDetector()

def extract_hed(image):
    """提取 HED 边缘图"""
    return hed_detector(image)
```

## 🧪 测试方法

### 命令行测试

```bash
# 方法 1: 直接运行 Python 脚本
python annotator/hed_opencv.py test_imgs/dog.png

# 方法 2: 使用 bat 脚本（Windows）
test_hed_detector.bat test_imgs/dog.png
```

**输出:**
1. 终端显示处理步骤
2. 弹出窗口对比：
   - Original Image
   - HED Edge Detection
   - Canny Edge Detection
3. 自动保存 `test_imgs/dog_hed.png`

### 代码测试

```python
from annotator.hed_opencv import HEDDetector
import cv2

# 加载图像
image = cv2.imread("test.jpg")

# 创建检测器
detector = HEDDetector()

# 执行检测
edges = detector(image)

# 保存结果
cv2.imwrite("output_hed.jpg", edges)
```

## 📋 依赖要求

### 模型文件
```
annotator/hed/
├── deploy.prototxt              # 网络结构 (~2KB)
└── hed_pretrained_bsds.caffemodel  # 预训练权重 (~56MB)
```

**下载地址:**
- [官方 GitHub](https://github.com/s9xie/hed)
- [OpenCV 示例模型库](https://github.com/opencv/opencv_extra)

### Python 依赖
- `opencv-python >= 3.3` (支持 DNN 模块)
- `numpy`

## 🎨 高级用法

### 1. 边缘强度调整

```python
detector = HEDDetector()
edges = detector(image)

# 增强边缘
edges_strong = cv2.convertScaleAbs(edges, alpha=1.5, beta=0)

# 柔化边缘
edges_soft = cv2.convertScaleAbs(edges, alpha=0.7, beta=0)
```

### 2. 边缘后处理

```python
# 连接断裂边缘
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

# 去除小噪声
edges_clean = cv2.morphologyEx(edges, cv2.MORPH_OPEN, kernel)
```

### 3. 多检测器融合

```python
# HED + Canny 融合
hed_edges = detector(image)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
canny_edges = cv2.Canny(gray, 50, 150)

# 取最大值
fused = cv2.max(hed_edges, canny_edges)

# 加权融合
blended = cv2.addWeighted(hed_edges, 0.7, canny_edges, 0.3, 0)
```

### 4. 用于图像修复

```python
from annotator.hed_opencv import HEDDetector
from cldm.model import create_model, load_state_dict

# 初始化
hed_detector = HEDDetector()
model = create_model('./models/cldm_v15.yaml').cpu()
model.load_state_dict(load_state_dict('./models/control_sd15_hed.pth'))

# 提取控制条件
image = cv2.imread("masked_image.jpg")
hed_control = hed_detector(image)
hed_control_rgb = cv2.cvtColor(hed_control, cv2.COLOR_GRAY2RGB)

# 归一化
control = hed_control_rgb.astype(np.float32) / 255.0
control = torch.from_numpy(control).permute(2, 0, 1).unsqueeze(0)

# 用于 ControlNet 修复...
```

## 📖 参考实现对比

### OpenCV 官方示例
```python
# OpenCV 官方 HED 示例（简化版）
net = cv2.dnn.readNetFromCaffe(protoPath, modelPath)
blob = cv2.dnn.blobFromImage(image, ...)
net.setInput(blob)
hed = net.forward()
```

### 本实现优势
- ✅ 封装为可复用的类
- ✅ 添加错误处理和验证
- ✅ 提供便捷函数和多种调用方式
- ✅ 完善的文档和测试脚本
- ✅ 与现有项目无缝集成

## 🔗 相关文档

- **使用说明**: `HED_DETECTOR_USAGE.md`
- **原始论文**: Xie & Tu, 2015 "Holistically-Nested Edge Detection"
- **OpenCV 教程**: [HED with OpenCV](https://docs.opencv.org/master/)
- **项目主文档**: `README_INPAINTING.md`

## 📝 版本历史

### v1.0.0 (2025-11-20)
- ✅ 初始实现
- ✅ 基于 OpenCV 官方教程
- ✅ 完整的 `HEDDetector` 类
- ✅ 命令行测试功能
- ✅ 详细文档和示例

---

**实现参考**: [PyImageSearch HED Tutorial](https://pyimagesearch.com/2019/03/04/holistically-nested-edge-detection-with-opencv-and-deep-learning/)  
**创建时间**: 2025-11-20  
**作者**: ControlNet Inpainting Project

