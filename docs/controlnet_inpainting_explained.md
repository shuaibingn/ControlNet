# ControlNet + DDIM 图像补全详解

## 📚 目录
1. [核心思想](#核心思想)
2. [整体架构](#整体架构)
3. [补全逻辑流程](#补全逻辑流程)
4. [数学原理](#数学原理)
5. [与其他方法的对比](#与其他方法的对比)

---

## 核心思想

### 1. 基础概念

**ControlNet 的图像补全 = Stable Diffusion + 条件控制 + 掩码融合**

核心思想可以用三个关键词概括：
- **条件生成**：使用额外的控制信号（边缘、深度等）引导生成
- **掩码融合**：在每个去噪步骤中，将已知区域和生成区域融合
- **渐进去噪**：通过 DDIM 采样逐步从噪声恢复到清晰图像

### 2. 关键创新点

```
传统 Stable Diffusion Inpainting:
  随机噪声 → 去噪 → 生成内容

ControlNet Inpainting:
  随机噪声 + 边缘控制 + 文本提示 → 条件去噪 → 与已知区域融合 → 生成内容
  └────────────────────────────────┘
         在每一步都进行控制和融合
```

---

## 整体架构

### 架构图

```
┌─────────────────────────────────────────────────────────────────────┐
│                        ControlNet 图像补全系统                         │
└─────────────────────────────────────────────────────────────────────┘

输入层:
┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐
│  原始图像     │  │   掩码        │  │  控制条件     │  │  文本提示     │
│  (x_orig)    │  │  (mask)      │  │  (edges/    │  │  (prompt)    │
│              │  │              │  │   depth)     │  │              │
└──────┬───────┘  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘
       │                 │                 │                 │
       ▼                 ▼                 ▼                 ▼
┌─────────────────────────────────────────────────────────────────────┐
│                          编码到潜空间                                  │
│  ┌─────────────────┐                  ┌────────────────────────┐    │
│  │ VAE Encoder     │                  │ CLIP Text Encoder      │    │
│  │ x_orig → z_orig │                  │ prompt → c_text        │    │
│  └─────────────────┘                  └────────────────────────┘    │
│  ┌─────────────────┐                  ┌────────────────────────┐    │
│  │ Mask Downscale  │                  │ ControlNet Encoder     │    │
│  │ mask → z_mask   │                  │ edges → c_control      │    │
│  └─────────────────┘                  └────────────────────────┘    │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      DDIM 采样循环 (T → 0)                            │
│                                                                       │
│  每个时间步 t:                                                         │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ 1. 掩码融合 (Inpainting Conditioning)                        │    │
│  │    z_t = z_orig_noised * mask + z_t * (1 - mask)            │    │
│  │    └─> 保留已知区域，只生成未知区域                             │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                │                                      │
│                                ▼                                      │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ 2. ControlNet 前向传播                                        │    │
│  │    ┌──────────────┐                                          │    │
│  │    │ ControlNet   │ ← c_control (边缘/深度)                  │    │
│  │    │   Branch     │                                          │    │
│  │    └──────┬───────┘                                          │    │
│  │           │ (控制信号)                                         │    │
│  │           ▼                                                   │    │
│  │    ┌──────────────┐                                          │    │
│  │    │  Locked      │ ← z_t, t, c_text                        │    │
│  │    │  UNet Copy   │                                          │    │
│  │    └──────┬───────┘                                          │    │
│  │           │ (特征)                                            │    │
│  │           ▼                                                   │    │
│  │    ┌──────────────┐                                          │    │
│  │    │ Trainable    │ ← 控制信号注入                            │    │
│  │    │    UNet      │                                          │    │
│  │    └──────┬───────┘                                          │    │
│  │           │                                                   │    │
│  │           ▼                                                   │    │
│  │    预测噪声 ε_θ(z_t, t, c_text, c_control)                    │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                │                                      │
│                                ▼                                      │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ 3. Classifier-Free Guidance (CFG)                            │    │
│  │    ε_cond = ε_θ(z_t, t, c_text, c_control)                  │    │
│  │    ε_uncond = ε_θ(z_t, t, ∅, c_control)                     │    │
│  │    ε_final = ε_uncond + scale * (ε_cond - ε_uncond)        │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                │                                      │
│                                ▼                                      │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ 4. DDIM 去噪步骤                                              │    │
│  │    预测 x_0: x̂_0 = (z_t - √(1-ᾱ_t) * ε) / √ᾱ_t             │    │
│  │    计算 z_{t-1}:                                             │    │
│  │      方向 = √(1-ᾱ_{t-1}) * ε                                 │    │
│  │      z_{t-1} = √ᾱ_{t-1} * x̂_0 + 方向                        │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                │                                      │
│                                ▼                                      │
│                         循环直到 t = 0                                │
└─────────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────────┐
│                          解码到图像空间                                │
│                     z_0 → VAE Decoder → x_final                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 补全逻辑流程

### 详细步骤

#### 阶段 1: 预处理 (Preprocessing)

```python
# 1. 加载和编码图像
img = load_image("dog.png")          # (H, W, 3), 范围 [-1, 1]
mask = create_mask(...)              # (H, W), 1=保留, 0=修复

# 2. 编码到潜空间
z_orig = VAE.encode(img)             # (1, 4, H/8, W/8)
z_mask = downsample(mask)            # (1, 4, H/8, W/8)

# 3. 准备控制条件
edges = canny_edge_detection(img)    # (H, W, 3)
c_control = ControlNet.encode(edges) # 控制特征

# 4. 准备文本条件
c_text = CLIP.encode("a cute dog")   # 文本嵌入
```

#### 阶段 2: 采样循环 (Sampling Loop)

```python
# 初始化：从纯噪声开始
z_T = torch.randn_like(z_orig)  # 随机噪声

# DDIM 采样：从 T 到 0
for t in reversed(range(T)):
    # === 步骤 1: 掩码融合（Inpainting 的关键！）===
    # 给原图加上 t 时间步的噪声
    z_orig_noised = forward_diffusion(z_orig, t)
    
    # 融合：已知区域用原图，未知区域用当前生成
    z_t = z_orig_noised * z_mask + z_t * (1 - z_mask)
    #     └────已知区域────┘   └───生成区域───┘
    
    # === 步骤 2: 条件去噪 ===
    # 模型预测噪声（有条件）
    eps_cond = model(z_t, t, c_text, c_control)
    
    # 模型预测噪声（无条件）
    eps_uncond = model(z_t, t, empty_text, c_control)
    
    # === 步骤 3: Classifier-Free Guidance ===
    # 增强文本提示的影响
    eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)
    
    # === 步骤 4: DDIM 去噪 ===
    # 预测干净图像 x_0
    x0_pred = (z_t - sqrt(1 - alpha_bar_t) * eps) / sqrt(alpha_bar_t)
    
    # 计算 z_{t-1}（确定性采样，无随机噪声）
    direction = sqrt(1 - alpha_bar_{t-1}) * eps
    z_{t-1} = sqrt(alpha_bar_{t-1}) * x0_pred + direction

# 最终得到 z_0
img_final = VAE.decode(z_0)
```

#### 阶段 3: 解码 (Decoding)

```python
# 从潜空间解码回图像空间
img_result = VAE.decode(z_0)  # (1, 3, H, W)
```

---

## 数学原理

### 1. DDIM 采样公式

DDIM 的核心思想是**确定性采样**，没有随机噪声：

```
给定 z_t，预测 z_{t-1}:

1. 预测 x_0:
   x̂_0 = (z_t - √(1-ᾱ_t) · ε_θ) / √ᾱ_t

2. 计算 z_{t-1}:
   z_{t-1} = √ᾱ_{t-1} · x̂_0 + √(1-ᾱ_{t-1}) · ε_θ
           └─────信号部分────┘   └─────噪声部分─────┘
```

其中：
- `ε_θ`: 模型预测的噪声
- `ᾱ_t = ∏(1 - β_i)`: 累积噪声系数
- `√ᾱ_t`: 信号保留比例
- `√(1-ᾱ_t)`: 噪声比例

### 2. 掩码融合公式

**关键**：在每个时间步 t，将已知区域和生成区域融合：

```python
# 前向扩散：给原图加噪声
z_orig_noised = √ᾱ_t · z_orig + √(1-ᾱ_t) · ε
              └─────────q_sample(z_orig, t)─────────┘

# 掩码融合
z_t = z_orig_noised · mask + z_t · (1 - mask)
```

**为什么这样做？**
- 已知区域（mask=1）：始终使用原图加噪版本，保持一致性
- 未知区域（mask=0）：使用模型生成的内容
- 边界区域：自然过渡，因为两者在相同的噪声水平

### 3. Classifier-Free Guidance

增强文本提示的影响：

```
ε_final = ε_uncond + w · (ε_cond - ε_uncond)

其中:
- ε_uncond: 无文本提示的预测
- ε_cond: 有文本提示的预测
- w: 引导强度 (通常 7-15)
- w=1: 正常条件生成
- w>1: 增强文本影响
```

### 4. ControlNet 条件注入

ControlNet 通过**零卷积层**将控制信号注入 UNet：

```
UNet 特征: h_i
控制特征: control_i ← ControlNet(c_control)

融合后特征: h'_i = h_i + zero_conv(control_i)
                        └──初始为 0，训练中学习──┘
```

好处：
- 初始时不影响预训练权重（zero_conv 输出为 0）
- 训练过程中逐渐学习控制信号的影响
- 保留原始 Stable Diffusion 的生成能力

---

## 与其他方法的对比

### 1. ControlNet vs 传统 Stable Diffusion Inpainting

| 特性 | SD Inpainting | ControlNet Inpainting |
|------|---------------|----------------------|
| **控制精度** | 低（仅文本） | 高（文本+边缘/深度等） |
| **结构保持** | 差 | 好 |
| **训练方式** | 微调整个模型 | 冻结原模型+训练 ControlNet |
| **灵活性** | 低 | 高（可切换不同控制条件） |
| **边界融合** | 一般 | 好（条件引导） |

### 2. ControlNet vs RePaint

| 特性 | ControlNet (DDIM) | RePaint (DDPM) |
|------|-------------------|----------------|
| **采样方式** | 确定性（DDIM） | 随机性（DDPM） |
| **速度** | 快（20-50 步） | 慢（需要跳跃重采样） |
| **条件控制** | 有（边缘/深度等） | 无（纯扩散） |
| **边界融合** | 逐步融合 | 重采样融合 |
| **适用场景** | 结构化修复 | 自然修复 |

### 3. ControlNet vs LaMa/MAT

| 特性 | LaMa/MAT | ControlNet |
|------|----------|------------|
| **模型类型** | 卷积网络 | 扩散模型 |
| **速度** | 非常快（前向传播） | 慢（迭代采样） |
| **质量** | 好（小区域） | 优秀（大区域） |
| **多样性** | 无 | 有（可生成多个结果） |
| **条件控制** | 无 | 有 |

---

## 代码实现细节

### 核心代码片段

```python
# cldm/ddim_hacked.py - DDIM 采样循环

def ddim_sampling(self, cond, shape, mask=None, x0=None, ...):
    # 初始化
    img = torch.randn(shape, device=device)  # z_T
    
    # 时间步序列（从 T 到 0）
    time_range = reversed(timesteps)
    
    for i, step in enumerate(time_range):
        ts = torch.full((b,), step, device=device)
        
        # === 关键：掩码融合 ===
        if mask is not None:
            # 给原图加噪声（前向扩散）
            img_orig = self.model.q_sample(x0, ts)
            
            # 融合：已知区域用原图，未知区域用生成
            img = img_orig * mask + (1. - mask) * img
        
        # === DDIM 去噪步骤 ===
        img, pred_x0 = self.p_sample_ddim(
            img, cond, ts,
            unconditional_guidance_scale=cfg_scale,
            unconditional_conditioning=uncond
        )
    
    return img
```

```python
# cldm/cldm.py - ControlNet 前向传播

class ControlNet(nn.Module):
    def forward(self, x, timesteps, context, hint):
        # hint: 控制条件（边缘、深度等）
        
        # 1. 编码控制提示
        guided_hint = self.input_hint_block(hint)
        
        # 2. ControlNet 编码器（复制 UNet 结构）
        outs = []
        h = x
        for module in self.input_blocks:
            h = module(h, emb, context)
            outs.append(h)
        
        h = self.middle_block(h, emb, context)
        
        # 3. 通过零卷积输出控制信号
        control = [zero_conv(out) for zero_conv, out in 
                   zip(self.zero_convs, outs)]
        
        return control
```

---

## 总结

### ControlNet DDIM 补全的核心优势

✅ **精确控制**：通过边缘、深度等条件精确控制生成内容  
✅ **保持一致性**：掩码融合确保已知区域不变  
✅ **高质量生成**：利用 Stable Diffusion 的强大生成能力  
✅ **灵活性高**：可以切换不同的控制条件（边缘、深度、姿态等）  
✅ **可解释性**：每个步骤都有明确的数学和物理意义  

### 适用场景

- 🎨 **艺术创作**：移除/替换图像中的物体
- 🏠 **室内设计**：修改房间布局
- 👤 **人物编辑**：替换人物姿态、服装
- 🏞️ **风景扩展**：扩展图像边界
- 🔧 **图像修复**：修复损坏的照片

---

## 参考资料

1. [ControlNet 论文](https://arxiv.org/abs/2302.05543)
2. [DDIM 论文](https://arxiv.org/abs/2010.02502)
3. [Stable Diffusion 论文](https://arxiv.org/abs/2112.10752)
4. [RePaint 论文](https://arxiv.org/abs/2201.09865)

