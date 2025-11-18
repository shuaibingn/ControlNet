# ControlNet 图像补全：核心思想总结

## 🎯 三句话总结

1. **掩码融合**：每个去噪步骤都将"已知区域"和"生成区域"融合，保证一致性
2. **条件控制**：用边缘/深度等条件精确引导生成内容的结构
3. **渐进去噪**：通过 DDIM 从噪声逐步还原，20-50 步完成

---

## 📐 核心架构（三层）

```
┌─────────────────────────────────────────────┐
│  第 1 层：输入编码                             │
│  • 图像 → VAE → 潜空间 (512→64)              │
│  • 掩码 → 缩放 → 潜掩码                       │
│  • 边缘 → ControlNet → 控制特征               │
│  • 文本 → CLIP → 文本嵌入                     │
└─────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────┐
│  第 2 层：采样循环 (核心！)                   │
│  for t in [50, 49, 48, ..., 1, 0]:          │
│    ① 掩码融合: 保留已知区域                   │
│    ② ControlNet: 边缘引导生成                │
│    ③ CFG: 增强文本影响                        │
│    ④ DDIM: 去噪一步                          │
└─────────────────────────────────────────────┘
                    ↓
┌─────────────────────────────────────────────┐
│  第 3 层：输出解码                            │
│  潜空间 → VAE Decoder → 最终图像 (64→512)    │
└─────────────────────────────────────────────┘
```

---

## 💡 关键创新：掩码融合

### 为什么需要掩码融合？

```python
# 问题：如果不融合，已知区域会被破坏
if not mask_fusion:
    result = denoise(random_noise)  # ❌ 整张图都重新生成

# 解决：每步融合，保留已知区域
if mask_fusion:
    for t in timesteps:
        known = add_noise(original_image, t)  # 给原图加相同噪声
        generated = denoise_one_step(noisy_image, t)
        result = known * mask + generated * (1 - mask)  # ✅ 只修复未知区域
```

### 关键代码（5 行）

```python
# cldm/ddim_hacked.py, Line 155-158

if mask is not None:
    img_orig = self.model.q_sample(x0, ts)  # 给原图加噪
    img = img_orig * mask + (1. - mask) * img  # 融合：已知+生成
```

**这就是整个 Inpainting 的核心！**

---

## 🎮 ControlNet 的作用

### 传统 Stable Diffusion

```
输入: 随机噪声 + 文本提示
输出: 根据文本生成图像

问题: 无法精确控制结构（只能描述，不能指定）
```

### ControlNet 增强

```
输入: 随机噪声 + 文本提示 + 边缘图/深度图/姿态...
输出: 根据文本和控制条件生成图像

优势: 精确控制结构！
```

### 工作原理

```
┌─────────────────┐
│  原始 UNet      │ ← 冻结权重（保留能力）
│  (Locked)       │
└────────┬────────┘
         │
         ├─────────────┐
         │             ↓
         │      ┌──────────────┐
         │      │ ControlNet   │ ← 可训练（学习控制）
         │      │   Branch     │
         │      └──────┬───────┘
         │             │
         │             ↓
         │       控制信号
         │             │
         └─────────────┴──────→ 融合输出
```

**妙处**：不破坏原模型，只添加控制能力！

---

## ⚡ DDIM vs DDPM

### DDPM（传统扩散）

```
特点: 随机采样，需要大量步数
公式: x_{t-1} = μ + σ · 随机噪声
步数: 1000 步才能得到好结果
```

### DDIM（加速采样）

```
特点: 确定性采样，大幅减少步数
公式: x_{t-1} = √ᾱ_{t-1} · x̂_0 + √(1-ᾱ_{t-1}) · ε
步数: 20-50 步即可
速度: 提升 20-50 倍！
```

**ControlNet 默认使用 DDIM，这就是为什么它很快！**

---

## 📊 完整数学流程

### 1. 前向扩散（加噪）

```
q(z_t | z_0) = N(√ᾱ_t · z_0, (1-ᾱ_t) · I)

简化: z_t = √ᾱ_t · z_0 + √(1-ᾱ_t) · ε
```

### 2. 反向去噪（DDIM）

```
给定 z_t，预测 z_{t-1}:

步骤 1: 预测 x̂_0 = (z_t - √(1-ᾱ_t) · ε_θ) / √ᾱ_t
步骤 2: z_{t-1} = √ᾱ_{t-1} · x̂_0 + √(1-ᾱ_{t-1}) · ε_θ
```

### 3. 掩码融合

```
z_t_fused = z_orig_noised · mask + z_t · (1 - mask)
```

### 4. Classifier-Free Guidance

```
ε_final = ε_uncond + w · (ε_cond - ε_uncond)
```

---

## 🆚 方法对比

| 方法 | 速度 | 质量 | 控制精度 | 适用场景 |
|------|------|------|----------|----------|
| **LaMa** | ⚡⚡⚡ | ⭐⭐⭐ | 无 | 小区域快速修复 |
| **SD Inpainting** | ⚡⚡ | ⭐⭐⭐ | 低（仅文本） | 一般修复 |
| **ControlNet** | ⚡ | ⭐⭐⭐⭐⭐ | 高 | 精确结构修复 |
| **RePaint** | 🐢 | ⭐⭐⭐⭐⭐ | 无 | 最高质量修复 |

---

## 💻 最小可运行代码

```python
# 完整的 ControlNet 图像补全流程（简化版）

# 1. 准备
img, mask, edges = prepare_inputs()
z0 = vae.encode(img)
z_mask = resize(mask, (64, 64))

# 2. 采样
z_t = torch.randn_like(z0)

for t in reversed(range(50)):
    # 掩码融合（核心！）
    z_orig_t = add_noise(z0, t)
    z_t = z_orig_t * z_mask + z_t * (1 - z_mask)
    
    # ControlNet 预测
    eps = model(z_t, t, text="dog", control=edges)
    
    # DDIM 去噪
    x0_pred = (z_t - sqrt_one_minus_alpha[t] * eps) / sqrt_alpha[t]
    z_t = sqrt_alpha[t-1] * x0_pred + sqrt_one_minus_alpha[t-1] * eps

# 3. 解码
result = vae.decode(z_t)
```

**仅 15 行代码！**

---

## 🎓 理解检查清单

理解 ControlNet 图像补全，你应该能回答：

- [ ] 为什么每步都要融合掩码？
  <details>
  <summary>答案</summary>
  保证已知区域在整个去噪过程中保持一致，不被修改
  </details>

- [ ] 为什么要给原图加噪声？
  <details>
  <summary>答案</summary>
  让已知区域和生成区域的噪声水平一致，才能自然融合
  </details>

- [ ] ControlNet 如何不破坏原模型？
  <details>
  <summary>答案</summary>
  通过零卷积层，初始时控制信号为 0，不影响原模型输出
  </details>

- [ ] DDIM 为什么比 DDPM 快？
  <details>
  <summary>答案</summary>
  确定性采样，可以跳过很多步骤，20-50 步即可
  </details>

- [ ] CFG 的作用是什么？
  <details>
  <summary>答案</summary>
  放大有条件和无条件的差异，增强文本提示的影响
  </details>

---

## 📚 深入阅读

1. **详细技术文档**：[controlnet_inpainting_explained.md](docs/controlnet_inpainting_explained.md)
   - 完整的数学推导
   - 架构详解
   - 代码实现

2. **可视化教程**：[controlnet_inpainting_visual.md](docs/controlnet_inpainting_visual.md)
   - 图形化解释
   - 逐步演示
   - 实例分析

3. **RePaint 对比**：[repaint_resampling.md](docs/repaint_resampling.md)
   - RePaint vs ControlNet
   - 重采样机制
   - 性能对比

---

## 🚀 快速开始

```bash
# 使用 ControlNet 修复图像
python repaint_inpaint_dog.py --image dog.png --mask-ratio 0.4

# 对比 DDIM 和 RePaint
python example_repaint_comparison.py
```

---

## ⚖️ 选择建议

**选择 ControlNet (DDIM) 当你需要：**
- ✅ 精确的结构控制（边缘、深度等）
- ✅ 较快的生成速度（3-7 秒）
- ✅ 大面积修复
- ✅ 文本引导的创造性修复

**选择 RePaint (DDPM) 当你需要：**
- ✅ 最高质量的修复
- ✅ 最自然的边界融合
- ❌ 不在乎速度（60 秒+）
- ❌ 不需要额外的条件控制

**选择 LaMa 当你需要：**
- ✅ 极快速度（0.05 秒）
- ✅ 小区域修复
- ❌ 不需要高度创造性
- ❌ 不需要条件控制

---

**核心理念：ControlNet = Stable Diffusion 的生成能力 + 精确的结构控制 + 高效的采样**

