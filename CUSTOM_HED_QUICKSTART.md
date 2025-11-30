# 自定义 HED 快速开始

## ✨ 新功能

现在可以在 `gradio_object_removal.py` 中**上传自定义的 HED 边缘图**了！

如果您对自动生成的 HED 不满意，可以上传自己准备的边缘图。

---

## 🚀 5分钟快速上手

### 步骤 1: 生成边缘图（可选）

如果想从原图生成多种边缘图供选择：

```bash
# Windows
generate_custom_hed.bat test_imgs\dog.png

# 或 Python
python generate_custom_hed.py test_imgs/dog.png
```

这会生成多个边缘图：
- `canny_standard.png` - 标准 Canny
- `canny_detail.png` - 细节丰富
- `hed_enhanced.png` - 增强 HED
- `fused.png` - 混合边缘
- 等等...

### 步骤 2: 在界面中使用

1. 运行 `python gradio_object_removal.py`
2. 上传图像 → 检测物体 → 点击选择
3. 在"**自定义 HED 控制图（可选）**"部分：
   - ✅ 勾选"使用自定义 HED 图"
   - 📤 上传您准备好的边缘图
4. 点击"🚀 开始修复"

### 步骤 3: 查看结果

结果面板会显示：
```
✅ 修复完成！
HED来源: 自定义HED  ← 确认使用了您的图片
```

---

## 📖 三种使用方式

### 方式 1: 使用生成工具（推荐）

```bash
# 生成多种边缘图
python generate_custom_hed.py input.jpg

# 查看 custom_hed_outputs/ 文件夹
# 选择最满意的上传
```

**优点**: 一次生成多个选项，方便对比

### 方式 2: 使用在线工具

**Photoshop**:
- 滤镜 → 风格化 → 查找边缘

**GIMP** (免费):
- 滤镜 → 边缘检测 → Edge

**优点**: 图形界面，直观

### 方式 3: 手绘边缘

在任何绘图软件中：
- 黑色背景
- 用白色画笔绘制边缘
- 保存为 PNG

**优点**: 完全自由创作

---

## 🎯 什么时候使用自定义 HED？

### ✅ 推荐使用场景

| 情况 | 解决方案 |
|------|---------|
| 边缘太弱 | 使用 Canny 高阈值 或 HED 增强 |
| 太多细节 | 使用二值化简化版 |
| 想要创意效果 | 手绘边缘 |
| 特定结构控制 | 编辑自动 HED |

### ❌ 不需要场景

- 自动 HED 效果已经很好
- 快速预览测试
- 简单的物体擦除

---

## 💡 常见技巧

### 技巧 1: 快速生成多个选项

```bash
python generate_custom_hed.py my_image.jpg
```

一次生成 8+ 种边缘图，挑选最佳！

### 技巧 2: 增强特定区域

1. 自动生成 HED
2. 在图像编辑器中加强需要的边缘
3. 上传增强后的版本

### 技巧 3: 简化复杂边缘

如果 HED 太复杂：
- 用生成工具的"简化"版本
- 或在 Photoshop 中二值化

### 技巧 4: 混合多种方法

```bash
python generate_custom_hed.py image.jpg
# 使用生成的 "fused.png"（HED + Canny 混合）
```

---

## 📊 边缘图类型对比

| 类型 | 特点 | 适用场景 |
|------|------|---------|
| **Canny 标准** | 清晰、快速 | 通用场景 |
| **Canny 细节** | 细节丰富 | 纹理复杂的图像 |
| **Canny 强边缘** | 只保留主要结构 | 简洁风格 |
| **HED 标准** | 柔和、连续 | 自然图像 |
| **HED 增强** | 对比度高 | 边缘明显的场景 |
| **HED 简化** | 二值化、清晰 | 卡通风格 |
| **混合** | 综合优点 | 最佳质量 |

---

## 🔧 故障排除

### 问题 1: 上传后没有效果？

**检查**:
- ✅ 是否勾选了"使用自定义 HED 图"
- ✅ 确认上传了图片
- ✅ 查看状态显示"HED来源: 自定义HED"

### 问题 2: 图片尺寸不对？

**不用担心**: 程序会自动调整尺寸

### 问题 3: 效果不如预期？

**尝试**:
- 生成更多边缘图选项
- 调整边缘强度
- 尝试不同的边缘检测方法

---

## 📚 完整文档

- **详细教程**: `CUSTOM_HED_GUIDE.md`
- **生成工具**: `generate_custom_hed.py`
- **主程序**: `gradio_object_removal.py`

---

## 🎨 示例工作流

```
1. 原图: my_photo.jpg

2. 生成边缘选项:
   python generate_custom_hed.py my_photo.jpg
   → 生成 8 个边缘图

3. 预览选择:
   打开 custom_hed_outputs/
   选择 hed_enhanced.png（最清晰）

4. 使用:
   python gradio_object_removal.py
   → 上传原图
   → 检测物体
   → 点击选择
   → 勾选「使用自定义 HED」
   → 上传 hed_enhanced.png
   → 开始修复

5. 结果:
   ✅ 修复完成！HED来源: 自定义HED
```

---

**创建时间**: 2025-11-20  
**功能**: ✅ 已启用  
**难度**: ⭐⭐ (简单)



