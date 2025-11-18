# ControlNet 图像补全完全指南

欢迎！本仓库包含了 ControlNet 图像补全的完整实现和详细文档。

---

## 📖 文档导航

### 🎯 新手入门（推荐从这里开始）

1. **[快速总结](CONTROLNET_INPAINTING_SUMMARY.md)** ⭐ 推荐首选
   - 三句话理解核心思想
   - 最小可运行代码
   - 15 分钟快速掌握

2. **[可视化教程](docs/controlnet_inpainting_visual.md)** 🎨
   - 图形化解释每个步骤
   - 逐步可视化演示
   - 适合视觉学习者

### 🔬 深入理解

3. **[详细技术文档](docs/controlnet_inpainting_explained.md)** 📚
   - 完整的数学推导
   - 详细的架构分析
   - 与其他方法的对比
   - 代码实现细节

4. **[RePaint 重采样原理](docs/repaint_resampling.md)**
   - RePaint 算法详解
   - 与 DDIM 的区别
   - 重采样机制的数学原理

5. **[缺点与局限性](CONTROLNET_LIMITATIONS_SUMMARY.md)** ⚠️ 必读
   - 十大核心缺点分析
   - 使用决策树
   - 缓解措施
   - 与其他方法对比

### 🚀 实战指南

6. **[5分钟快速开始](QUICK_START_INPAINT.md)** ⭐ 新手必读
   - 最简单的使用方法
   - 完整示例流程
   - 实际应用案例
   - 故障排查

7. **[简单修复脚本使用指南](INPAINT_SIMPLE_USAGE.md)**
   - inpaint_simple.py 详细说明
   - 输入要求
   - 参数调优
   - 批处理方法

8. **[RePaint 图像修复使用指南](REPAINT_DOG_USAGE.md)**
   - 命令行参数说明
   - 实例演示
   - 参数调优建议

9. **[RePaint 集成说明](REPAINT_INTEGRATION.md)**
   - 如何集成到现有代码
   - API 使用方法

---

## 🎯 学习路径推荐

### 路径 A: 快速上手（30 分钟）

```
1. CONTROLNET_INPAINTING_SUMMARY.md (15 分钟)
   └─ 理解核心思想和架构
   
2. 运行示例脚本 (10 分钟)
   └─ python repaint_inpaint_dog.py
   
3. REPAINT_DOG_USAGE.md (5 分钟)
   └─ 学习如何调参
```

### 路径 B: 深入理解（2 小时）

```
1. CONTROLNET_INPAINTING_SUMMARY.md (15 分钟)
   └─ 快速概览
   
2. controlnet_inpainting_visual.md (30 分钟)
   └─ 可视化理解每个步骤
   
3. controlnet_inpainting_explained.md (1 小时)
   └─ 深入数学原理和实现
   
4. 代码阅读 (15 分钟)
   └─ cldm/ddim_hacked.py
```

### 路径 C: 研究 RePaint（1 小时）

```
1. CONTROLNET_INPAINTING_SUMMARY.md (15 分钟)
   └─ 理解 DDIM 基础
   
2. repaint_resampling.md (30 分钟)
   └─ 学习 RePaint 原理
   
3. 运行对比实验 (15 分钟)
   └─ python example_repaint_comparison.py
```

---

## 🚀 快速开始

### 0. 最简单的方式（推荐新手）⭐

```bash
# 1. 创建测试数据
python create_test_data.py --input test_imgs/dog.png --output_dir my_test

# 2. 运行修复
python inpaint_simple.py \
    --masked_img my_test/dog_masked.png \
    --mask my_test/dog_mask.png \
    --prompt "a cute dog on grass"
```

详细教程: [5分钟快速开始](QUICK_START_INPAINT.md)

### 1. 基础图像修复

```bash
# 使用 ControlNet + DDIM（快速）
python repaint_inpaint_dog.py
```

### 2. 高质量修复

```bash
# 使用 RePaint 重采样（高质量但较慢）
python repaint_inpaint_dog.py \
    --steps 50 \
    --jump-length 10 \
    --jump-n-sample 10
```

### 3. 对比实验

```bash
# 对比 DDIM 和 RePaint 的效果
python example_repaint_comparison.py
```

---

## 📊 核心概念速查

### ControlNet 图像补全 = 3 个核心机制

```
┌─────────────────────────────────────────────────┐
│ 1. 掩码融合 (Mask Fusion)                        │
│    每步融合已知区域，保证一致性                    │
│    代码: img = img_orig*mask + img*(1-mask)      │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│ 2. ControlNet 条件控制                            │
│    使用边缘/深度等精确引导生成                     │
│    代码: eps = model(img, t, text, edges)        │
└─────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────┐
│ 3. DDIM 高效采样                                  │
│    确定性采样，20-50 步即可                        │
│    代码: x_0 = denoise(x_t, t)                   │
└─────────────────────────────────────────────────┘
```

### 关键代码位置

```
核心实现:
├─ cldm/ddim_hacked.py
│  ├─ Line 155-158: 掩码融合 ⭐⭐⭐
│  ├─ Line 164: DDIM 去噪步骤
│  ├─ Line 391: RePaint 重采样 (新增)
│  └─ Line 527: RePaint API
│
├─ cldm/cldm.py
│  ├─ Line 48: ControlNet 定义
│  └─ Line 200: 控制信号注入
│
└─ ldm/models/diffusion/ddpm.py
   ├─ Line 356: q_sample (前向扩散)
   └─ Line 1138: VAE 编码/解码
```

---

## 🎨 示例脚本

### 可用脚本列表

| 脚本 | 功能 | 推荐场景 |
|------|------|---------|
| `inpaint_simple.py` ⭐ | 简单修复（masked_img+mask） | 日常使用（推荐） |
| `create_test_data.py` | 创建测试数据 | 准备输入 |
| `repaint_inpaint_dog.py` | 单张图像修复（完整） | 高级使用 |
| `example_repaint_comparison.py` | DDIM vs RePaint 对比 | 质量评估 |
| `gradio_repaint_inpainting.py` | Web UI 交互式修复 | 演示和测试 |
| `test_repaint.py` | 功能测试 | 开发验证 |

### 快捷启动

```bash
# 简单修复（推荐）
python inpaint_simple.py --masked_img input.png --mask mask.png

# Windows 批处理
run_inpaint.bat

# RePaint 高质量修复
python repaint_inpaint_dog.py

# 创建测试数据
python create_test_data.py --input image.png
```

---

## 🔧 参数调优指南

### DDIM 采样参数

```python
--steps 20        # 快速预览
--steps 50        # 标准质量（推荐）
--steps 100       # 高质量

--cfg-scale 7.0   # 标准引导
--cfg-scale 9.0   # 增强文本影响（推荐）
--cfg-scale 12.0  # 强烈文本引导
```

### RePaint 重采样参数

```python
# 快速模式
--jump-length 20 --jump-n-sample 5

# 标准模式（推荐）
--jump-length 10 --jump-n-sample 10

# 高质量模式
--jump-length 5 --jump-n-sample 20
```

### 掩码参数

```python
--mask-ratio 0.2   # 小区域修复
--mask-ratio 0.4   # 中等区域（推荐）
--mask-ratio 0.6   # 大区域修复
```

---

## 💡 常见问题

### Q: DDIM 和 RePaint 有什么区别？

**DDIM**:
- ✅ 快速（3-7 秒）
- ✅ 确定性采样
- ✅ 支持 ControlNet 条件
- ❌ 边界可能不够自然

**RePaint**:
- ✅ 最自然的边界融合
- ✅ 最高质量
- ❌ 较慢（60 秒+）
- ❌ 不支持额外条件控制

**建议**: 日常使用 DDIM，追求极致质量用 RePaint

### Q: 如何选择控制条件？

| 控制条件 | 适用场景 | 模型 |
|---------|---------|------|
| **边缘 (Canny)** | 保持物体轮廓 | `control_sd15_canny.pth` |
| **深度 (Depth)** | 保持空间结构 | `control_sd15_depth.pth` |
| **法线 (Normal)** | 保持表面细节 | `control_sd15_normal.pth` |
| **姿态 (Pose)** | 人物修复 | `control_sd15_openpose.pth` |
| **语义分割 (Seg)** | 场景编辑 | `control_sd15_seg.pth` |

### Q: 内存不够怎么办？

```python
# 1. 减少采样步数
--steps 20

# 2. 减少 RePaint 跳跃
--jump-length 20 --jump-n-sample 5

# 3. 减小图像尺寸
# 在脚本中修改 IMAGE_SIZE = 256
```

### Q: 如何提高修复质量？

```python
# 1. 增加采样步数
--steps 100

# 2. 调整 CFG scale
--cfg-scale 9.0  # 增强文本影响

# 3. 使用 RePaint
# 边界更自然，质量更高

# 4. 优化文本提示
--prompt "high quality, detailed, professional photograph"

# 5. 调整掩码大小
# 确保掩码边界在物体边缘
```

---

## 🔬 技术细节

### 算法对比

```
┌──────────────┬──────────┬──────────┬──────────┬──────────┐
│    方法      │  采样类型 │  步数    │  质量    │  速度    │
├──────────────┼──────────┼──────────┼──────────┼──────────┤
│ DDPM         │  随机    │  1000    │  ⭐⭐⭐  │  🐢      │
│ DDIM         │  确定性  │  20-50   │  ⭐⭐⭐⭐ │  ⚡⚡    │
│ RePaint      │  随机+跳跃│ 250+     │  ⭐⭐⭐⭐⭐│  🐢🐢    │
│ ControlNet   │  DDIM+控制│ 20-50   │  ⭐⭐⭐⭐⭐│  ⚡      │
└──────────────┴──────────┴──────────┴──────────┴──────────┘
```

### 数学公式速查

**DDIM 采样**:
```
x̂_0 = (x_t - √(1-ᾱ_t) · ε) / √ᾱ_t
x_{t-1} = √ᾱ_{t-1} · x̂_0 + √(1-ᾱ_{t-1}) · ε
```

**掩码融合**:
```
x_t = x_orig_noised · mask + x_t · (1 - mask)
```

**Classifier-Free Guidance**:
```
ε = ε_uncond + w · (ε_cond - ε_uncond)
```

---

## 📦 项目结构

```
ControlNet/
├── cldm/                          # ControlNet 核心实现
│   ├── ddim_hacked.py            # DDIM + RePaint 采样器 ⭐
│   ├── cldm.py                   # ControlNet 模型定义
│   └── model.py                  # 模型加载工具
│
├── docs/                          # 文档目录
│   ├── controlnet_inpainting_explained.md    # 详细技术文档
│   ├── controlnet_inpainting_visual.md       # 可视化教程
│   └── repaint_resampling.md                 # RePaint 原理
│
├── models/                        # 预训练模型
│   ├── control_sd15_canny.pth    # Canny 边缘控制
│   ├── control_sd15_depth.pth    # 深度控制
│   └── ...
│
├── test_imgs/                     # 测试图像
│   ├── dog.png
│   └── ...
│
├── repaint_inpaint_dog.py        # 主脚本 ⭐
├── example_repaint_comparison.py # 对比脚本
├── gradio_repaint_inpainting.py  # Web UI
│
├── CONTROLNET_INPAINTING_SUMMARY.md  # 快速总结 ⭐
├── REPAINT_DOG_USAGE.md              # 使用指南
├── REPAINT_INTEGRATION.md            # 集成说明
└── README_INPAINTING.md              # 本文档
```

---

## 🎓 学习资源

### 论文

1. **ControlNet**: [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543)
2. **DDIM**: [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)
3. **RePaint**: [Inpainting using Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2201.09865)
4. **Stable Diffusion**: [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752)

### 相关项目

- [Official ControlNet](https://github.com/lllyasviel/ControlNet)
- [Official RePaint](https://github.com/andreas128/RePaint)
- [Stable Diffusion](https://github.com/CompVis/stable-diffusion)

---

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

---

## 📄 许可

本项目遵循原始 ControlNet 和 RePaint 项目的许可协议。

---

## 🌟 开始探索

根据你的需求选择：

- **快速了解**: [CONTROLNET_INPAINTING_SUMMARY.md](CONTROLNET_INPAINTING_SUMMARY.md)
- **图形化学习**: [controlnet_inpainting_visual.md](docs/controlnet_inpainting_visual.md)
- **深入研究**: [controlnet_inpainting_explained.md](docs/controlnet_inpainting_explained.md)
- **立即使用**: `python repaint_inpaint_dog.py`

**Happy Inpainting! 🎨**

