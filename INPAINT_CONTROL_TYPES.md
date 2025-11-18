# ControlNet 图像修复 - 控制类型指南

## 🎨 支持的控制类型

`inpaint_simple.py` 现在支持多种控制类型，可以根据不同场景选择最合适的方式！

---

## 📊 控制类型对比

### 1. **HED（推荐⭐⭐⭐⭐⭐）**

```bash
python inpaint_simple.py \
    --masked_img your_masked.png \
    --mask your_mask.png \
    --control_type hed
```

**特点：**
- 软边缘检测，多层次
- 边缘柔和、自然
- **最适合图像修复**
- 给模型适度的结构引导

**适用场景：**
- ✅ 人物修复
- ✅ 室内场景
- ✅ 需要保持结构但要自然过渡

**模型要求：** `control_sd15_hed.pth`

---

### 2. **Canny（经典但不够柔和）**

```bash
python inpaint_simple.py \
    --masked_img your_masked.png \
    --mask your_mask.png \
    --control_type canny \
    --canny_low 100 \
    --canny_high 200
```

**特点：**
- 硬边缘检测
- 边缘清晰但生硬
- 可能产生人工痕迹

**适用场景：**
- ⚠️ 建筑物（需要硬边缘）
- ⚠️ 对结构要求极其精确

**模型要求：** `control_sd15_canny.pth`

**参数调整：**
- `--canny_low 50 --canny_high 100`：检测更多边缘
- `--canny_low 150 --canny_high 300`：只检测强边缘

---

### 3. **Depth（保持空间结构）**

```bash
python inpaint_simple.py \
    --masked_img your_masked.png \
    --mask your_mask.png \
    --control_type depth
```

**特点：**
- 深度图引导
- 保持3D空间关系
- 适合有明显远近关系的场景

**适用场景：**
- ✅ 室内场景（保持空间深度）
- ✅ 风景（保持远近）
- ✅ 物体遮挡关系复杂的场景

**模型要求：** `control_sd15_depth.pth`

---

### 4. **Scribble（简化边缘）**

```bash
python inpaint_simple.py \
    --masked_img your_masked.png \
    --mask your_mask.png \
    --control_type scribble
```

**特点：**
- 简化的边缘
- 给模型更多自由
- 在HED基础上简化

**适用场景：**
- ✅ 需要创意修复
- ✅ 原图结构不够清晰
- ✅ 想要更自然的结果

**模型要求：** `control_sd15_scribble.pth`

---

### 5. **None（纯文本引导⭐⭐⭐⭐⭐）**

```bash
python inpaint_simple.py \
    --masked_img your_masked.png \
    --mask your_mask.png \
    --control_type none \
    --prompt "detailed description of the scene"
```

**特点：**
- 无结构控制
- 完全依赖文本提示
- **最自然的修复**
- 速度稍快

**适用场景：**
- ✅ 修复区域较小
- ✅ 周围上下文信息充足
- ✅ 追求最自然的效果
- ✅ 控制条件提取失败时的回退方案

**优势：**
- 不需要额外模型
- 边界最自然
- 完全基于上下文推理

---

## 🎯 推荐使用策略

### 场景推荐表

```
┌─────────────────┬─────────────┬─────────────────┐
│   场景          │  推荐方法   │   备选方法      │
├─────────────────┼─────────────┼─────────────────┤
│ 人物照片        │ HED / None  │ Depth           │
│ 室内场景        │ HED         │ Depth           │
│ 建筑物          │ Canny       │ HED             │
│ 风景照          │ None / HED  │ Depth           │
│ 物体移除        │ HED / None  │ Scribble        │
│ 创意修复        │ None        │ Scribble        │
│ 大面积修复      │ None        │ HED             │
│ 小面积修复      │ None        │ HED             │
└─────────────────┴─────────────┴─────────────────┘
```

---

## 📝 使用示例

### 示例 1：人物修复（推荐 HED）

```bash
python inpaint_simple.py \
    --masked_img portrait_masked.png \
    --mask portrait_mask.png \
    --control_type hed \
    --prompt "professional portrait, natural lighting, high quality" \
    --steps 50 \
    --cfg_scale 9.0
```

**为什么选 HED？**
- 保持人物轮廓，但边缘柔和
- 肤色过渡自然
- 不会产生硬边缘

---

### 示例 2：风景照（推荐 None）

```bash
python inpaint_simple.py \
    --masked_img landscape_masked.png \
    --mask landscape_mask.png \
    --control_type none \
    --prompt "beautiful natural landscape, mountains, trees, blue sky" \
    --steps 50 \
    --cfg_scale 9.0
```

**为什么选 None？**
- 风景没有严格的结构要求
- 纯文本引导更自然
- 边界融合最好

---

### 示例 3：室内场景（推荐 Depth）

```bash
python inpaint_simple.py \
    --masked_img room_masked.png \
    --mask room_mask.png \
    --control_type depth \
    --prompt "cozy living room, modern interior" \
    --steps 50
```

**为什么选 Depth？**
- 保持空间关系
- 墙壁、家具的远近正确
- 透视一致

---

### 示例 4：建筑修复（Canny）

```bash
python inpaint_simple.py \
    --masked_img building_masked.png \
    --mask building_mask.png \
    --control_type canny \
    --canny_low 100 \
    --canny_high 200 \
    --prompt "modern architecture, clean lines"
```

**为什么选 Canny？**
- 建筑需要硬边缘
- 线条必须笔直
- 结构精确

---

## 🔄 实验对比流程

**想知道哪种最好？试试这个流程：**

```bash
# 1. 先试 None（最快，最自然）
python inpaint_simple.py --control_type none

# 2. 如果需要更多结构引导，试 HED
python inpaint_simple.py --control_type hed

# 3. 如果场景有明显深度，试 Depth
python inpaint_simple.py --control_type depth

# 4. 对比结果，选择最好的
```

---

## ⚙️ 模型文件要求

```
models/
├── control_sd15_canny.pth     # Canny 边缘（默认已有）
├── control_sd15_hed.pth       # HED（需要下载）⭐
├── control_sd15_depth.pth     # 深度图（需要下载）
├── control_sd15_scribble.pth  # Scribble（需要下载）
└── cldm_v15.yaml              # 配置文件
```

**如果模型不存在：**
- HED/Depth/Scribble 会自动回退到 Canny
- None 不需要特定模型

---

## 💡 优化建议

### 1. 控制强度调整

虽然脚本默认控制强度为 1.0，但可以在代码中修改：

```python
# 在 inpaint_simple.py 中修改
control_strength = 0.5  # 降低到 0.5，给模型更多自由
```

### 2. 文本提示的重要性

**对于 None 模式，文本提示至关重要：**

❌ 差：`"a scene"`  
⚠️ 一般：`"a person with a dog"`  
✅ 好：`"a person with a cute dog by the fireplace, cozy interior, warm lighting"`  
✅✅ 最好：`"a person sitting with a cute fluffy dog by a brick fireplace, cozy living room interior, warm ambient lighting, professional photo, high quality, detailed"`

### 3. 参数组合建议

```bash
# 追求质量
--control_type hed --steps 100 --cfg_scale 9.0

# 平衡质量和速度
--control_type hed --steps 50 --cfg_scale 9.0

# 追求自然
--control_type none --steps 50 --cfg_scale 7.0

# 快速预览
--control_type none --steps 20 --cfg_scale 7.0
```

---

## 🎨 输出文件说明

运行后，会在 `inpaint_results/` 生成：

```
inpaint_results/
├── xxx_inpainted.png              # 最终修复结果
├── input_masked.png                # 输入图像
├── input_mask.png                  # 输入掩码
├── hed_control.png                 # 过滤后的控制图（只含已知区域）
└── hed_control_full.png            # 完整控制图（包含修复区域）
```

**对比两个控制图可以看到：**
- `_full`: 包含修复区域的控制信息（可能有虚假边缘）
- 无后缀: 只保留已知区域（正确的引导信息）

---

## 🏆 总结

### 最佳实践

1. **首选 HED** - 适合大部分场景，平衡性最好
2. **备选 None** - 追求最自然效果，小区域修复
3. **特殊场景** - 根据具体需求选择 Depth/Canny

### 选择流程

```
需要精确结构？
├─ 是 → 建筑物？
│        ├─ 是 → Canny
│        └─ 否 → HED
└─ 否 → 追求最自然？
         ├─ 是 → None
         └─ 否 → HED
```

---

**开始实验吧！🎨**

```bash
# 最简单的开始：
python inpaint_simple.py \
    --masked_img your_image.png \
    --mask your_mask.png \
    --control_type hed
```

