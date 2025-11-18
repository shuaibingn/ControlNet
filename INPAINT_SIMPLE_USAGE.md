# ControlNet 简单修复脚本使用指南

## 📝 简介

`inpaint_simple.py` 是一个简化的 ControlNet 图像修复脚本，专注于实际使用场景。

### 核心特点

- ✅ **输入简单**：只需 masked_img + mask
- ✅ **易于使用**：命令行参数清晰
- ✅ **灵活控制**：可选文本提示和边缘控制
- ✅ **自动处理**：自动从输入推断原始图像

---

## 🚀 快速开始

### 基本用法（默认使用 HED）

```bash
python inpaint_simple.py \
    --masked_img path/to/masked.png \
    --mask path/to/mask.png
```

### 选择控制类型

```bash
# HED 软边缘（推荐）⭐
python inpaint_simple.py \
    --masked_img masked.png \
    --mask mask.png \
    --control_type hed

# 无控制（最自然）⭐⭐⭐⭐⭐
python inpaint_simple.py \
    --masked_img masked.png \
    --mask mask.png \
    --control_type none

# Canny 硬边缘
python inpaint_simple.py \
    --masked_img masked.png \
    --mask mask.png \
    --control_type canny
```

### 带文本提示

```bash
python inpaint_simple.py \
    --masked_img masked.png \
    --mask mask.png \
    --control_type hed \
    --prompt "a beautiful landscape, high quality"
```

---

## 📥 输入要求

### 1. Masked Image (已遮挡的图像)

- **格式**: PNG, JPG 等常见格式
- **内容**: 需要修复的图像，遮挡区域可以是任何颜色
- **示例**:
  ```
  ┌─────────────┐
  │  █████████  │  原始图像，但中间部分
  │  ███ ? ███  │  被遮挡/损坏
  │  █████████  │
  └─────────────┘
  ```

### 2. Mask (掩码图像)

- **格式**: PNG, JPG 等（会自动转为灰度）
- **规则**:
  - **白色 (255)** = 保留区域（不修复）
  - **黑色 (0)** = 修复区域（需要修复）
- **示例**:
  ```
  ┌─────────────┐
  │  █████████  │  白色 = 保留
  │  ███   ███  │  黑色 = 修复
  │  █████████  │
  └─────────────┘
  ```

### 3. Prompt (文本提示) - 可选

- **格式**: 字符串
- **作用**: 引导生成内容的风格和内容
- **示例**:
  - `"high quality, detailed"`
  - `"a beautiful garden with flowers"`
  - `"modern architecture, professional photo"`

---

## 🎛️ 参数说明

### 必需参数

| 参数 | 说明 | 示例 |
|------|------|------|
| `--masked_img` | 已遮挡的图像路径 | `path/to/masked.png` |
| `--mask` | 掩码图像路径 | `path/to/mask.png` |

### 可选参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--control_type` | `hed` | 控制类型：hed, canny, depth, scribble, none |
| `--prompt` | `"high quality, detailed"` | 文本提示 |
| `--output` | 自动生成 | 输出文件路径 |
| `--output_dir` | `./inpaint_results` | 输出目录 |
| `--steps` | `50` | DDIM 采样步数 |
| `--cfg_scale` | `9.0` | CFG 引导强度 |
| `--seed` | `42` | 随机种子 |
| `--image_size` | `512` | 图像尺寸 |
| `--canny_low` | `100` | Canny 低阈值（仅 canny 模式） |
| `--canny_high` | `200` | Canny 高阈值（仅 canny 模式） |

### 控制类型说明 ⭐ 重要

| 类型 | 特点 | 适用场景 | 推荐度 |
|------|------|----------|--------|
| `hed` | 软边缘，自然 | 大部分场景 | ⭐⭐⭐⭐⭐ |
| `none` | 无控制，纯文本 | 追求自然 | ⭐⭐⭐⭐⭐ |
| `canny` | 硬边缘，精确 | 建筑物 | ⭐⭐⭐ |
| `depth` | 深度引导 | 室内场景 | ⭐⭐⭐⭐ |
| `scribble` | 简化边缘 | 创意修复 | ⭐⭐⭐ |

详细对比请看：[控制类型指南](INPAINT_CONTROL_TYPES.md)

### 模型参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model` | `./models/control_sd15_canny.pth` | ControlNet 模型路径 |
| `--config` | `./models/cldm_v15.yaml` | 模型配置文件 |

---

## 💡 使用示例

### 示例 1: 基础修复

```bash
python inpaint_simple.py \
    --masked_img test_imgs/dog_masked.png \
    --mask test_imgs/dog_mask.png
```

**输出**:
- `inpaint_results/dog_masked_inpainted.png` - 修复结果
- `inpaint_results/input_masked.png` - 输入图像
- `inpaint_results/input_mask.png` - 输入掩码
- `inpaint_results/edges.png` - 边缘检测

---

### 示例 2: 自定义文本提示

```bash
python inpaint_simple.py \
    --masked_img building.png \
    --mask building_mask.png \
    --prompt "modern architecture, blue sky, professional photography"
```

**效果**: 生成现代建筑风格，蓝天背景

---

### 示例 3: 高质量模式

```bash
python inpaint_simple.py \
    --masked_img portrait.png \
    --mask portrait_mask.png \
    --prompt "professional portrait, high quality, detailed" \
    --steps 100 \
    --cfg_scale 12.0
```

**效果**: 更高质量，但耗时更长

---

### 示例 4: 快速预览

```bash
python inpaint_simple.py \
    --masked_img test.png \
    --mask test_mask.png \
    --steps 20 \
    --cfg_scale 7.0
```

**效果**: 快速生成预览（质量略低）

---

### 示例 5: 仅文本引导（无边缘控制）

```bash
python inpaint_simple.py \
    --masked_img abstract.png \
    --mask abstract_mask.png \
    --prompt "abstract art, colorful" \
    --no_control
```

**效果**: 不使用边缘控制，更自由的生成

---

### 示例 6: 指定输出路径

```bash
python inpaint_simple.py \
    --masked_img input.png \
    --mask mask.png \
    --output my_result.png \
    --output_dir ./my_results
```

**输出**: `./my_results/my_result.png`

---

## 🎨 准备输入数据

### 方法 1: 使用图像编辑软件

1. **在 Photoshop/GIMP 中**:
   - 打开原图
   - 用黑色笔刷涂抹需要修复的区域
   - 保存为 `masked.png`
   
2. **创建掩码**:
   - 新建黑白图像
   - 白色 = 保留区域
   - 黑色 = 修复区域
   - 保存为 `mask.png`

### 方法 2: 使用 Python 脚本

```python
from PIL import Image, ImageDraw
import numpy as np

# 加载原图
img = Image.open('original.png')
width, height = img.size

# 创建掩码
mask = Image.new('L', (width, height), 255)  # 全白
draw = ImageDraw.Draw(mask)

# 在中心绘制黑色矩形（修复区域）
x1, y1 = width // 4, height // 4
x2, y2 = 3 * width // 4, 3 * height // 4
draw.rectangle([x1, y1, x2, y2], fill=0)

# 保存掩码
mask.save('mask.png')

# 创建 masked_img（用灰色填充修复区域）
img_array = np.array(img)
mask_array = np.array(mask) / 255.0

masked_array = img_array.copy()
for i in range(3):
    masked_array[:, :, i] = img_array[:, :, i] * mask_array

masked_img = Image.fromarray(masked_array.astype(np.uint8))
masked_img.save('masked.png')
```

### 方法 3: 使用现成的工具

- [remove.bg](https://www.remove.bg/) - 自动生成掩码
- [Segment Anything](https://segment-anything.com/) - 交互式分割
- GIMP 的选择工具 → 导出为掩码

---

## 📊 参数调优指南

### 采样步数 (--steps)

```
20 步:  快速预览      (2-3 秒)   质量: ⭐⭐⭐
50 步:  标准质量      (5-7 秒)   质量: ⭐⭐⭐⭐  ← 推荐
100步:  高质量        (10-15秒)  质量: ⭐⭐⭐⭐⭐
```

### CFG Scale (--cfg_scale)

```
1.0:   无引导，完全随机
5.0:   轻微引导
7.0:   标准引导            ← 平衡
9.0:   强引导              ← 推荐
12.0:  非常强的引导
15.0+: 可能过度饱和
```

### 边缘检测阈值

```
Canny 低阈值 / 高阈值:
50  / 100:  检测更多边缘（包括弱边缘）
100 / 200:  标准检测          ← 推荐
150 / 300:  只检测强边缘
```

---

## 🐛 常见问题

### Q1: 提示 "RuntimeError: CUDA out of memory"

**解决方法**:
```bash
# 方法 1: 减少图像尺寸
--image_size 256

# 方法 2: 减少采样步数
--steps 20

# 方法 3: 使用 CPU (慢)
# 修改代码中的 .cuda() 为 .cpu()
```

### Q2: 修复结果边界不自然

**解决方法**:
```bash
# 方法 1: 增加采样步数
--steps 100

# 方法 2: 调整 CFG scale
--cfg_scale 7.0  # 降低，让生成更自然

# 方法 3: 优化文本提示
--prompt "seamless, natural transition, high quality"

# 方法 4: 尝试不使用边缘控制
--no_control
```

### Q3: 修复区域颜色不匹配

**解决方法**:
```bash
# 在文本提示中描述颜色
--prompt "same color as surrounding, natural lighting"
```

### Q4: 小物体修复效果差

**解决方法**:
```bash
# 增加图像尺寸（如果内存允许）
--image_size 768

# 或使用更适合小物体的方法（LaMa）
```

### Q5: 修复速度太慢

**解决方法**:
```bash
# 减少步数
--steps 20

# 减小图像尺寸
--image_size 256

# 使用更快的方法（LaMa）用于简单任务
```

---

## 📈 性能优化

### 批处理脚本

```bash
#!/bin/bash
# batch_inpaint.sh

for img in images/*.png; do
    basename=$(basename "$img" .png)
    python inpaint_simple.py \
        --masked_img "$img" \
        --mask "masks/${basename}_mask.png" \
        --output "results/${basename}_result.png" \
        --steps 50
done
```

### Python 批处理

```python
import os
import subprocess

image_dir = 'images/'
mask_dir = 'masks/'
output_dir = 'results/'

for img_file in os.listdir(image_dir):
    if img_file.endswith('.png'):
        basename = img_file.replace('.png', '')
        
        cmd = [
            'python', 'inpaint_simple.py',
            '--masked_img', os.path.join(image_dir, img_file),
            '--mask', os.path.join(mask_dir, f'{basename}_mask.png'),
            '--output', os.path.join(output_dir, f'{basename}_result.png'),
            '--steps', '50'
        ]
        
        subprocess.run(cmd)
```

---

## 🔗 相关文档

- [ControlNet 原理详解](docs/controlnet_inpainting_explained.md)
- [ControlNet 缺点分析](CONTROLNET_LIMITATIONS_SUMMARY.md)
- [方法对比](METHOD_COMPARISON.md)
- [RePaint 使用指南](REPAINT_DOG_USAGE.md)

---

## 💡 最佳实践

### 1. 文本提示建议

```bash
# 通用高质量
--prompt "high quality, detailed, professional"

# 人物照片
--prompt "professional portrait, natural lighting, detailed"

# 风景照
--prompt "beautiful landscape, natural, high resolution"

# 建筑
--prompt "modern architecture, clean lines, professional photography"

# 艺术作品
--prompt "artistic, creative, high quality artwork"
```

### 2. 质量 vs 速度权衡

```
快速预览:  --steps 20  --cfg_scale 7.0
标准质量:  --steps 50  --cfg_scale 9.0  ← 推荐
高质量:    --steps 100 --cfg_scale 9.0
```

### 3. 掩码设计技巧

- ✅ 沿物体边缘绘制掩码
- ✅ 避免过于复杂的形状
- ✅ 留一点边界（不要紧贴物体）
- ❌ 避免太碎片化的掩码
- ❌ 避免掩码太大（> 70%）

---

## 🎉 开始使用

```bash
# 1. 准备数据
# - 有一张 masked.png (已遮挡的图像)
# - 有一张 mask.png (掩码)

# 2. 运行脚本
python inpaint_simple.py \
    --masked_img masked.png \
    --mask mask.png \
    --prompt "your description here"

# 3. 查看结果
# 在 inpaint_results/ 目录下
```

**就这么简单！** 🎨

