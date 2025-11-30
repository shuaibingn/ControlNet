# 自定义 HED 控制图使用指南

## 📖 功能说明

在 `gradio_object_removal.py` 中，现在可以**上传自定义的 HED 边缘图**来控制图像修复效果，而不是使用自动提取的 HED。

这个功能适合以下场景：
- ✅ 对自动提取的 HED 不满意
- ✅ 想要更精确地控制边缘结构
- ✅ 使用其他边缘检测方法（Canny、XDoG等）
- ✅ 手绘边缘图以实现创意效果

---

## 🚀 使用步骤

### 1. 基本流程

```
1. 上传原图 → 检测物体 → 点击选择要擦除的物体
2. 勾选"使用自定义 HED 图"
3. 上传您准备好的边缘图
4. 调整其他参数
5. 点击"开始修复"
```

### 2. 详细操作

#### 步骤 1-3: 正常流程
按照正常流程上传图像、检测物体、选择要擦除的物体。

#### 步骤 4: 启用自定义 HED
在"自定义 HED 控制图（可选）"部分：
- ✅ 勾选"使用自定义 HED 图"
- 会出现一个图像上传框

#### 步骤 5: 上传自定义 HED
点击上传框，选择您的边缘图文件。

#### 步骤 6: 开始修复
点击"🚀 开始修复"按钮。

**提示**：结果中会显示"HED来源: 自定义HED"，确认使用了您的图片。

---

## 🎨 如何准备自定义 HED 图

### 方法 1: 使用 Canny 边缘检测

```python
import cv2
import numpy as np

# 读取图像
image = cv2.imread("input.jpg")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Canny 边缘检测
edges = cv2.Canny(gray, 50, 150)

# 保存
cv2.imwrite("custom_hed.png", edges)
```

### 方法 2: 使用在线工具

**Photoshop**:
1. 打开图像
2. 滤镜 → 风格化 → 查找边缘
3. 调整对比度/亮度
4. 保存为 PNG/JPG

**GIMP** (免费):
1. 打开图像
2. 滤镜 → 边缘检测 → Edge
3. 调整参数
4. 导出图像

### 方法 3: 使用 Python HED 检测器

```python
from annotator.hed_opencv import HEDDetector
import cv2

# 初始化 HED
detector = HEDDetector()

# 提取边缘
image = cv2.imread("input.jpg")
edges = detector(image)

# 可选：调整边缘强度
edges_enhanced = cv2.convertScaleAbs(edges, alpha=1.5, beta=0)

# 保存
cv2.imwrite("custom_hed.png", edges_enhanced)
```

### 方法 4: 手绘边缘图

使用任何绘图软件（Paint、Photoshop、Procreate等）：
1. 新建与原图相同尺寸的画布
2. 使用黑色背景
3. 用白色画笔绘制想要的边缘结构
4. 保存为图像文件

---

## 📐 图像格式要求

### ✅ 支持的格式
- **图片格式**: PNG, JPG, JPEG, BMP
- **颜色模式**: 灰度图或 RGB 图（会自动转为灰度）
- **尺寸**: 任意尺寸（会自动调整）

### 💡 推荐设置
- **颜色**: 黑底白边（或灰度图）
- **尺寸**: 与原图相同（避免缩放失真）
- **清晰度**: 边缘清晰，避免模糊

### ⚠️ 注意事项
- 图像会自动调整到与原图相同的尺寸
- RGB 图会自动转换为灰度
- 像素值会归一化到 [0, 255] 范围

---

## 🎯 使用技巧

### 技巧 1: 增强特定边缘

如果自动 HED 检测到的某些边缘太弱：
```python
# 先获取自动 HED
auto_hed = detector(image)

# 在关键区域手动加强
# 使用图像编辑软件画上额外的边缘
# 然后上传这个增强后的 HED
```

### 技巧 2: 简化边缘

如果自动 HED 太复杂：
```python
# 二值化简化
_, edges_simple = cv2.threshold(auto_hed, 127, 255, cv2.THRESH_BINARY)
cv2.imwrite("simplified_hed.png", edges_simple)
```

### 技巧 3: 混合不同边缘检测方法

```python
# HED 边缘
hed_edges = hed_detector(image)

# Canny 边缘
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
canny_edges = cv2.Canny(gray, 50, 150)

# 融合：取最大值
fused = cv2.max(hed_edges, canny_edges)
cv2.imwrite("fused_hed.png", fused)
```

### 技巧 4: 保留区域的边缘

只在保留区域（非 mask 区域）提取边缘：
```python
# 假设 mask: 1=保留, 0=修复
edges_masked = (hed_map * mask).astype(np.uint8)
cv2.imwrite("masked_hed.png", edges_masked)
```

---

## 📊 效果对比

| 场景 | 自动 HED | 自定义 HED | 推荐 |
|------|---------|-----------|------|
| **快速预览** | ✅ | ❌ | 自动 |
| **精确控制** | ❌ | ✅ | 自定义 |
| **复杂场景** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ | 自定义 |
| **创意效果** | ❌ | ✅ | 自定义 |
| **简单场景** | ⭐⭐⭐⭐⭐ | ⭐⭐⭐ | 自动 |

---

## 🔧 实际案例

### 案例 1: 增强建筑边缘

**问题**: 自动 HED 在建筑物边缘检测不够清晰

**解决方案**:
1. 使用 Canny 提取建筑边缘（阈值调高）
2. 与自动 HED 融合
3. 上传融合后的边缘图

```python
# 提取清晰的建筑边缘
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
building_edges = cv2.Canny(gray, 100, 200)  # 高阈值

# 与 HED 融合
auto_hed = hed_detector(image)
enhanced = cv2.addWeighted(auto_hed, 0.7, building_edges, 0.3, 0)

cv2.imwrite("enhanced_hed.png", enhanced)
```

### 案例 2: 简化人像边缘

**问题**: 自动 HED 在人像上检测了太多细节（头发、皮肤纹理）

**解决方案**:
1. 使用 HED 提取边缘
2. 应用模糊去除细节
3. 二值化得到简洁边缘

```python
auto_hed = hed_detector(image)

# 模糊去除细节
blurred = cv2.GaussianBlur(auto_hed, (5, 5), 0)

# 二值化
_, simplified = cv2.threshold(blurred, 100, 255, cv2.THRESH_BINARY)

cv2.imwrite("simplified_portrait.png", simplified)
```

### 案例 3: 手绘创意边缘

**问题**: 想要创意性地修复，不遵循原有结构

**解决方案**:
1. 在绘图软件中手绘想要的边缘结构
2. 上传手绘边缘图
3. ControlNet 会按照手绘结构生成内容

**示例**: 将窗户改成拱形
- 手绘拱形窗户的边缘
- 上传为自定义 HED
- 修复后得到拱形窗户

---

## 🆚 自动 vs 自定义对比

### 使用自动 HED（默认）

**优点**:
- ✅ 零操作，自动提取
- ✅ 速度快
- ✅ 适合大部分场景

**缺点**:
- ⚠️ 可能检测到不需要的边缘
- ⚠️ 某些边缘可能太弱或太强
- ⚠️ 无法精确控制

### 使用自定义 HED

**优点**:
- ✅ 完全可控
- ✅ 可以增强/减弱特定边缘
- ✅ 支持创意编辑
- ✅ 可以使用任何边缘检测方法

**缺点**:
- ⚠️ 需要额外准备边缘图
- ⚠️ 需要一定的图像处理知识
- ⚠️ 花费更多时间

---

## 💡 常见问题

### Q1: 上传的图片尺寸不对怎么办？

**A**: 不用担心，程序会自动调整到合适尺寸。但为了最佳效果，建议使用与原图相同尺寸的边缘图。

### Q2: 可以上传彩色图片吗？

**A**: 可以！程序会自动转换为灰度图。但推荐直接上传灰度图以获得更可预测的效果。

### Q3: 如何知道是否使用了自定义 HED？

**A**: 查看结果面板的"状态"文本框，会显示"HED来源: 自定义HED"。

### Q4: 自定义 HED 是否影响两阶段补全？

**A**: 不影响。启用两阶段补全后，程序会先补全您的自定义 HED，然后用补全后的完整 HED 引导原图修复。

### Q5: 边缘图是黑底白边还是白底黑边？

**A**: 推荐黑底白边（白色表示边缘），这是标准的边缘图格式。但程序可以处理任何对比度的图像。

---

## 🎓 进阶教程

### 创建专业级自定义 HED

```python
import cv2
import numpy as np
from annotator.hed_opencv import HEDDetector

# 1. 读取原图
image = cv2.imread("input.jpg")

# 2. 自动提取 HED 作为基础
detector = HEDDetector()
base_hed = detector(image)

# 3. 增强对比度
enhanced = cv2.convertScaleAbs(base_hed, alpha=1.5, beta=-20)

# 4. 形态学处理：连接断裂边缘
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
closed = cv2.morphologyEx(enhanced, cv2.MORPH_CLOSE, kernel)

# 5. 去除小噪声
opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel)

# 6. 可选：只保留强边缘
_, strong_edges = cv2.threshold(opened, 127, 255, cv2.THRESH_BINARY)

# 7. 保存最终版本
cv2.imwrite("professional_hed.png", strong_edges)
```

---

## 📚 相关资源

- **HED 检测器使用**: `annotator/hed_opencv.py`
- **示例脚本**: `example_use_hed.py`
- **主界面**: `gradio_object_removal.py`

---

**创建时间**: 2025-11-20  
**功能版本**: v2.0 with Custom HED Support



