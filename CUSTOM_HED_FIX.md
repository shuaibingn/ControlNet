# 自定义 HED 功能修复说明

## 🐛 问题描述

**之前的行为**：上传的自定义 HED 图会被 mask 过滤，导致只保留了保留区域的边缘，修复区域的边缘被清空。

**用户期望**：上传的自定义 HED 应该**完整使用**，不被 mask 过滤。

## ✅ 已修复

### 修改内容

在 `gradio_object_removal.py` 的 `inpaint_with_controlnet` 函数中（约第 224-247 行）：

**之前的代码**：
```python
# 所有 HED（自动和自定义）都会被 mask 过滤
hed_filtered = (hed_map * mask_smooth).astype(np.uint8)
```

**修复后的代码**：
```python
# 自定义 HED 完整使用，不过滤
if custom_hed is not None:
    print("  💡 使用完整的自定义 HED（不进行 mask 过滤）")
    hed_control_base = hed_map.astype(np.float32) / 255.0
else:
    # 自动提取的 HED 仍然需要过滤
    hed_filtered = (hed_map * mask_smooth).astype(np.uint8)
    hed_control_base = hed_filtered.astype(np.float32) / 255.0
```

### 新行为

| HED 来源 | 是否过滤 | 说明 |
|---------|---------|------|
| **自动提取** | ✅ 是 | 用 mask 过滤，只保留保留区域的边缘 |
| **自定义上传** | ❌ 否 | **完整使用**，不进行 mask 过滤 |

---

## 🧪 验证方法

### 方法 1: 使用测试脚本（推荐）

```bash
# 生成测试文件（包含特殊 X 图案的 HED）
python test_custom_hed_usage.py

# 运行主程序
python gradio_object_removal.py

# 在界面中：
# 1. 上传 test_input_image.png
# 2. 点击中心区域创建 mask
# 3. 勾选「使用自定义 HED 图」
# 4. 上传 test_custom_hed_pattern.png
# 5. 开始修复
```

**期望结果**：
- ✅ HED 控制图中看到完整的 X 图案、矩形和圆形
- ✅ 终端显示：`💡 使用完整的自定义 HED（不进行 mask 过滤）`
- ✅ 状态显示：`HED来源: 自定义HED`

### 方法 2: 手动验证

1. 准备一张图像和一个自定义 HED 图
2. 在 HED 图上画一些明显的标记（如彩色线条）
3. 在界面中上传并勾选自定义 HED
4. 查看输出的"HED控制图"
5. 应该能看到您画的标记**完整保留**，包括修复区域

---

## 💡 使用说明

### 场景 1: 想要完整使用边缘图

**适用于**：
- 您已经手动编辑好了边缘图
- 您想在整张图上应用统一的边缘控制
- 您的 HED 图已经考虑了修复区域的结构

**操作**：
- ✅ 勾选「使用自定义 HED 图」
- ✅ 上传您的完整 HED 图
- ✅ 直接修复

**结果**：完整使用您的 HED 图。

### 场景 2: 想要只在保留区域使用边缘

**适用于**：
- 您只想在保留区域使用自定义边缘
- 修复区域不需要边缘控制

**操作**：
两种方法：

**方法 A（推荐）**：使用自动 HED
- ❌ 不勾选自定义 HED
- 使用自动提取（会自动过滤）

**方法 B**：预先处理自定义 HED
```python
import cv2
import numpy as np

# 读取您的自定义 HED
custom_hed = cv2.imread("my_hed.png", 0)

# 读取 mask（1=保留，0=修复）
mask = cv2.imread("my_mask.png", 0) / 255.0

# 过滤：只保留保留区域的边缘
filtered_hed = (custom_hed * mask).astype(np.uint8)

# 保存
cv2.imwrite("my_hed_filtered.png", filtered_hed)

# 上传 my_hed_filtered.png
```

---

## 📊 行为对比

### 示例场景

假设：
- 原图：一张风景照
- Mask：中心有一个物体要擦除
- 自定义 HED：一张完整的边缘图（包含物体边缘）

### 修复前的行为（有问题）

```
自定义 HED（完整） 
    ↓
被 mask 过滤 ❌
    ↓
只剩保留区域的边缘
    ↓
修复区域缺少边缘引导
    ↓
结果不理想
```

### 修复后的行为（正确）

```
自定义 HED（完整）
    ↓
完整使用 ✅
    ↓
包含修复区域的边缘结构
    ↓
ControlNet 根据完整边缘生成
    ↓
结果更好
```

---

## 🔧 终端输出标志

### 使用自定义 HED 时，您应该看到：

```
正在加载模型...
  ✅ ControlNet 加载完成
  ✅ YOLO 加载完成
  ✅ HED (Legacy) 加载完成
✅ 所有模型加载完成！

Running on local URL: http://127.0.0.1:7860

[用户操作：上传图像、选择物体、勾选自定义HED、上传HED图、开始修复]

  使用自定义 HED 图                        ← 确认使用了自定义图
  💡 使用完整的自定义 HED（不进行 mask 过滤） ← 确认不会被过滤
  [两阶段补全] ...（如果启用）
```

### 使用自动 HED 时：

```
[用户操作：开始修复]

  自动提取 HED 图                          ← 自动提取
  [正常的过滤流程]
```

---

## ❓ 常见问题

### Q1: 为什么修改了这个行为？

**A**: 之前的实现假设所有 HED 图都需要过滤，但对于自定义 HED：
- 用户可能已经精心编辑过
- 用户可能想要完整控制边缘结构
- 自动过滤会破坏用户的编辑意图

### Q2: 如果我想要过滤自定义 HED 怎么办？

**A**: 在上传前自己用 Python/Photoshop 等工具处理，或者直接使用自动 HED。

### Q3: 两阶段补全模式下会怎样？

**A**: 自定义 HED 仍然完整使用：
1. 阶段1：不会补全 HED（因为已经是完整的）
2. 阶段2：用您的完整 HED 引导图像修复

实际上，使用自定义 HED 时，两阶段模式的阶段1会被跳过。

### Q4: 如何确认自定义 HED 被使用了？

**A**: 三个标志：
1. 终端输出：`使用自定义 HED 图`
2. 终端输出：`💡 使用完整的自定义 HED（不进行 mask 过滤）`
3. 状态栏：`HED来源: 自定义HED`

---

## 📚 相关文档

- **使用指南**: `CUSTOM_HED_QUICKSTART.md`
- **详细教程**: `CUSTOM_HED_GUIDE.md`
- **测试脚本**: `test_custom_hed_usage.py`

---

**修复时间**: 2025-11-20  
**版本**: v2.1  
**状态**: ✅ 已修复



