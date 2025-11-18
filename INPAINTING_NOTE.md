# ⚠️ 关于 ControlNet 与图像修复 (Inpainting) 的重要说明

## 🐛 问题现象

运行 `example_repaint_comparison.py` 时，修复区域出现**彩色噪点/马赛克**，如下图：

```
[原始图像] → [修复后] ❌ 修复区域有彩色碎片
```

## 🔍 根本原因

**ControlNet Canny 模型不是为 Inpainting 设计的！**

### 模型对比

| 模型 | 设计用途 | Inpainting 能力 |
|------|----------|-----------------|
| **ControlNet Canny** (`control_sd15_canny.pth`) | 边缘图 → 图像生成 | ❌ 不支持 |
| **ControlNet Depth** (`control_sd15_depth.pth`) | 深度图 → 图像生成 | ❌ 不支持 |
| **ControlNet Pose** (`control_sd15_openpose.pth`) | 姿态 → 图像生成 | ❌ 不支持 |
| **Standard SD 1.5** | 文本 → 图像生成 + Inpainting | ✅ 支持 |
| **SD Inpainting Model** | 专门为 Inpainting 训练 | ✅✅ 最佳 |

### 为什么会出现噪点？

1. **训练目标不匹配**
   - ControlNet Canny 训练目标：根据**边缘图**生成完整图像
   - Inpainting 需求：根据**已知区域**修复未知区域

2. **控制信号冲突**
   - 边缘检测来自完整图像（包括需要修复的区域）
   - 模型被边缘信息"误导"，无法正确修复

3. **模型从未见过 inpainting 任务**
   - ControlNet Canny 训练时没有 mask 概念
   - 不知道如何处理"保留"和"修复"区域的区别

## ✅ 正确的解决方案

### 方案 1: 使用标准 SD 1.5 模型 (推荐)

```python
# 不要用 ControlNet Canny
# model.load_state_dict(load_state_dict('./models/control_sd15_canny.pth'))

# 使用标准 SD 1.5
from ldm.util import instantiate_from_config
from omegaconf import OmegaConf

config = OmegaConf.load("configs/stable-diffusion/v1-inference.yaml")
model = instantiate_from_config(config.model)
model.load_state_dict(torch.load("models/v1-5-pruned.ckpt")["state_dict"])
```

### 方案 2: 使用 SD Inpainting 专用模型 (最佳)

下载地址: https://huggingface.co/runwayml/stable-diffusion-inpainting

```python
# 使用 SD Inpainting 模型
model.load_state_dict(torch.load("models/sd-v1-5-inpainting.ckpt"))
```

### 方案 3: 使用在线工具

如果没有合适的模型，可以使用在线工具：

1. **Hugging Face Spaces**
   - https://huggingface.co/spaces/fffiloni/stable-diffusion-inpainting
   
2. **原始 RePaint 项目**
   - https://github.com/andreas128/RePaint
   - 提供预训练的 inpainting 模型

3. **AUTOMATIC1111 WebUI**
   - https://github.com/AUTOMATIC1111/stable-diffusion-webui
   - 内置 inpainting 功能

## 🎯 ControlNet 的正确用途

ControlNet 擅长的是**条件生成**，不是修复：

### ✅ 适合的任务

```python
# 1. 边缘 → 图像
edge_map = detect_edges(image)
result = controlnet_canny.generate(edge_map, prompt="a beautiful landscape")

# 2. 姿态 → 人物
pose = detect_pose(image)
result = controlnet_pose.generate(pose, prompt="a person dancing")

# 3. 深度 → 场景
depth_map = estimate_depth(image)
result = controlnet_depth.generate(depth_map, prompt="a room interior")
```

### ❌ 不适合的任务

```python
# Inpainting (图像修复)
result = controlnet_canny.inpaint(image, mask)  # ❌ 会产生噪点

# 应该用:
result = sd_inpainting.inpaint(image, mask)  # ✅ 正确
```

## 🔧 如何修改现有代码

### 当前代码（有问题）

```python
# example_repaint_comparison.py
model = create_model('./models/cldm_v15.yaml').cpu()
model.load_state_dict(load_state_dict('./models/control_sd15_canny.pth'))  # ❌

# 使用 mask 进行修复
samples = sampler.sample(mask=mask_latent, x0=x0_latent, ...)  # ❌ 会有噪点
```

### 修改方案

**选项 A: 不使用修复功能（保持 ControlNet）**

```python
# 不传入 mask 和 x0，完全重新生成
samples = sampler.sample(
    conditioning=cond,
    # mask=None,  # 不使用 mask
    # x0=None,    # 不使用原图
    ...
)
# 这样会基于边缘图生成全新图像，而不是修复
```

**选项 B: 切换到 SD 模型（推荐）**

```python
# 使用标准 SD 1.5 或 SD Inpainting 模型
# (需要下载相应的模型文件)
```

## 📊 性能对比（理论）

| 场景 | ControlNet Canny | SD Inpainting | RePaint + SD |
|------|-----------------|---------------|--------------|
| 边缘生成 | ⭐⭐⭐⭐⭐ | ⭐⭐ | ⭐⭐ |
| 简单修复 | ⭐ (噪点) | ⭐⭐⭐⭐ | ⭐⭐⭐⭐ |
| 复杂修复 | ❌ (失败) | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 边界质量 | ❌ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |

## 🎓 理解 RePaint 的价值

RePaint 的重采样机制可以提升任何扩散模型的 inpainting 质量：

```
标准 SD Inpainting:          ⭐⭐⭐⭐
RePaint + SD Inpainting:     ⭐⭐⭐⭐⭐  (边界更自然)

ControlNet Canny:            ❌ (不支持 inpainting)
RePaint + ControlNet Canny:  ❌ (依然不支持)
```

**关键点：** RePaint 是一个采样策略，不能改变模型本身的能力。

## 💡 建议

### 如果你想体验 RePaint：

1. **最简单**：使用原始 RePaint 项目
   ```bash
   git clone https://github.com/andreas128/RePaint
   cd RePaint
   bash ./download.sh  # 下载预训练模型
   python test.py --conf_path confs/face_example.yml
   ```

2. **最实用**：在 AUTOMATIC1111 WebUI 中使用 inpainting
   - 已集成多种 inpainting 模型
   - 界面友好
   - 支持各种参数调整

3. **学习目的**：理解 RePaint 的重采样机制
   - 查看本项目的 `cldm/ddim_hacked.py` 中的实现
   - 核心在 `repaint_sampling()` 方法
   - 重点是跳跃式时间步调度

### 如果你想在本项目中修复图像：

当前环境**不适合** inpainting，建议：

1. 使用 ControlNet 的原始功能（边缘→图像生成）
2. 下载 SD Inpainting 模型后再使用修复功能
3. 使用其他专门的 inpainting 工具

## 📝 总结

| 想做什么 | 用什么工具 |
|---------|-----------|
| 边缘图生成图像 | ✅ ControlNet Canny (本项目) |
| 简单图像修复 | ✅ SD Inpainting 模型 |
| 高质量修复 | ✅ RePaint + SD Inpainting |
| 复杂边界修复 | ✅ RePaint 重采样 |
| ❌ ControlNet Canny 修复 | ❌ 不支持（会有噪点） |

---

**本项目的 RePaint 集成是有价值的**，但需要配合正确的基础模型使用。

如有问题，请查看:
- [RePaint 原始项目](https://github.com/andreas128/RePaint)
- [Stable Diffusion Inpainting](https://huggingface.co/runwayml/stable-diffusion-inpainting)

