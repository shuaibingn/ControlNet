# 硕士研究生学位论文选题报告及文献综述

---

## 基本信息

| 项目 | 内容 |
|------|------|
| **论文题目** | 基于ControlNet和扩散模型的图像补全技术研究 |
| **研究方向** | 计算机视觉与深度学习 |
| **学科专业** | 计算机科学与技术 |

---

# 第一部分：选题报告

## 一、选题背景与意义

### 1.1 研究背景

图像补全（Image Inpainting）是计算机视觉领域中的一个核心研究课题，其目标是根据图像的已知区域信息，自动推断并填充缺失或损坏的区域，使修复后的图像在视觉上自然、连贯，与原始内容保持一致。这项技术在数字图像处理中具有广泛的应用价值，包括：图像修复与去噪、物体移除、图像编辑、老照片修复、视频补全等领域。

传统的图像补全方法主要分为两类：基于扩散的方法和基于样本的方法。基于扩散的方法通过偏微分方程将已知区域的像素信息向缺失区域传播，适合处理小面积的缺失区域，但在处理大面积缺失时往往产生模糊的结果。基于样本的方法通过在图像中搜索相似的纹理块来填充缺失区域，虽然能够处理较大的缺失区域，但容易产生重复纹理和不自然的边界。

近年来，随着深度学习技术的快速发展，基于神经网络的图像补全方法取得了显著进展。特别是生成对抗网络（Generative Adversarial Networks, GANs）的引入，极大地提升了图像补全的质量。然而，GAN方法存在训练不稳定、模式崩塌等问题，且生成的内容有时缺乏多样性和可控性。

2020年以来，扩散模型（Diffusion Models）作为一种新兴的生成模型，在图像生成领域展现出了卓越的性能。扩散模型通过逐步添加噪声和逆向去噪的过程来生成高质量图像，其生成的图像在质量和多样性方面均超越了传统GAN方法。2022年发布的Stable Diffusion模型更是将扩散模型推向了工业应用的前沿，其在潜在空间中进行扩散的设计大大降低了计算成本。

2023年，Zhang等人提出的ControlNet为扩散模型引入了精确的条件控制能力，使得用户可以通过边缘图、深度图、姿态图等条件来精确控制图像生成过程。这一技术突破为图像补全任务提供了新的可能性：不仅可以生成与周围区域风格一致的内容，还可以通过条件控制来保持结构的连贯性。

### 1.2 研究意义

#### 1.2.1 理论意义

本研究将扩散模型、条件控制机制和重采样策略相结合，探索一种新的图像补全框架。具体的理论贡献包括：

1. **扩散模型在图像补全中的应用机制研究**：深入分析扩散模型在有掩码条件下的采样机制，揭示掩码融合策略对生成质量的影响。

2. **条件控制与图像补全的融合策略**：研究如何利用ControlNet的条件控制能力来引导补全区域的结构生成，实现语义一致的图像补全。

3. **RePaint重采样机制的改进与优化**：在ControlNet框架下集成并改进RePaint论文提出的重采样策略，改善生成区域与已知区域的边界融合效果。

4. **平滑噪声过渡机制**：提出基于距离变换的噪声权重调节方法，实现补全边界的平滑过渡。

#### 1.2.2 实际意义

本研究的实际应用价值体现在以下几个方面：

1. **智能物体移除**：用户可以简单地点击图像中要移除的物体，系统自动识别并进行补全，大大简化了图像编辑流程。

2. **图像修复与增强**：可用于老照片修复、损坏图像恢复等场景，保持原有风格的同时补全缺失内容。

3. **创意图像编辑**：通过文本提示和条件控制，用户可以创造性地替换或补全图像的特定区域。

4. **工业应用支持**：研究成果可应用于电商图像处理、影视后期制作、数字媒体创作等领域。

### 1.3 研究目标

本研究的主要目标是：

1. 设计并实现一套基于ControlNet的高质量图像补全系统
2. 提出改进的噪声控制和边界融合策略
3. 实现用户友好的交互式图像补全界面
4. 对比分析不同补全策略的效果和性能

---

## 二、国内外研究现状

### 2.1 传统图像补全方法

#### 2.1.1 基于扩散的方法

早期的图像补全研究主要基于偏微分方程（PDE）的扩散机制。Bertalmio等人[1]在2000年提出的BSCB算法通过各向异性扩散将已知区域的信息传播到缺失区域。该方法模拟了物理扩散过程，能够较好地保持边缘的连续性。Telea[2]在2004年提出的快速行进方法（Fast Marching Method, FMM）基于距离变换进行图像修复，计算效率较高。然而，这类方法主要适用于小面积的缺失区域，当缺失区域较大时，容易产生模糊和失真。

#### 2.1.2 基于样本的方法

Criminisi等人[3]在2004年提出的基于样本的图像补全算法是该领域的里程碑工作。该方法通过计算边界像素的优先级，优先填充具有明显结构特征的区域，然后在图像中搜索最匹配的样本块进行填充。Barnes等人[4]在2009年提出的PatchMatch算法通过随机搜索策略大幅提升了样本匹配的效率，成为后续许多方法的基础。

### 2.2 基于深度学习的图像补全方法

#### 2.2.1 基于卷积神经网络的方法

Pathak等人[5]在2016年提出的Context Encoder是最早将深度学习应用于图像补全的工作之一。该方法采用编码器-解码器结构，并引入对抗损失来提升生成质量。Iizuka等人[6]在2017年提出的全局和局部一致性方法通过双判别器结构同时保证全局语义一致性和局部细节质量。

Liu等人[7]在2018年提出的部分卷积（Partial Convolution）方法针对不规则掩码进行了优化，通过自动更新掩码使得卷积操作只在有效区域进行。Yu等人[8]在2019年进一步提出了门控卷积（Gated Convolution），通过学习软门控机制自适应地选择特征，获得了更好的补全效果。

#### 2.2.2 基于Transformer的方法

随着Vision Transformer的兴起，研究者开始探索其在图像补全中的应用。Wan等人[9]在2021年提出的HFGI方法利用Transformer的全局建模能力，实现了高保真度的人脸补全。Zheng等人[10]提出的TFill方法通过双向Transformer学习图像的全局依赖关系。Dong等人[11]在2022年提出的ICT方法结合CNN和Transformer的优势，取得了当时最优的补全效果。

#### 2.2.3 基于生成对抗网络的方法

生成对抗网络（GAN）[12]的引入显著提升了图像补全的视觉质量。Yeh等人[13]在2017年首次将GAN应用于图像补全任务。Yu等人[14]在2018年提出的DeepFill方法引入上下文注意力机制，能够从远距离区域借用相关特征。DeepFill v2[15]进一步引入了门控卷积和SN-PatchGAN，提升了对不规则掩码的处理能力。

Nazeri等人[16]在2019年提出的EdgeConnect方法采用两阶段策略：首先预测缺失区域的边缘，然后以预测的边缘为引导进行图像补全。Zeng等人[17]提出的基于渐进重建的方法从粗糙到精细逐步生成补全内容。

然而，GAN方法存在以下问题：训练过程不稳定、容易发生模式崩塌、生成内容多样性有限、难以实现精确的语义控制。

### 2.3 基于扩散模型的图像生成与补全

#### 2.3.1 扩散模型基础

扩散模型（Diffusion Models）[18]是近年来发展最快的生成模型之一。其核心思想是定义一个前向扩散过程，逐步向数据添加高斯噪声直至纯噪声，然后学习一个逆向去噪过程来从噪声恢复数据。

Ho等人[19]在2020年提出的去噪扩散概率模型（DDPM）奠定了现代扩散模型的基础。给定数据分布$x_0 \sim q(x_0)$，前向过程定义为：

$$q(x_t|x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t}x_{t-1}, \beta_t\mathbf{I})$$

其中$\beta_t$是预定义的噪声调度。逆向过程学习一个参数化的高斯分布：

$$p_\theta(x_{t-1}|x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t, t), \Sigma_\theta(x_t, t))$$

Song等人[20]在2021年提出的去噪扩散隐式模型（DDIM）通过非马尔可夫采样过程显著加速了推理速度，将采样步数从1000步降低到20-50步，同时保持了生成质量。

#### 2.3.2 潜在扩散模型

Rombach等人[21]在2022年提出的潜在扩散模型（Latent Diffusion Models, LDM）是扩散模型发展的重要里程碑。该方法首先使用变分自编码器（VAE）将图像编码到低维潜在空间，然后在潜在空间中进行扩散过程。这种设计显著降低了计算成本，同时保持了高质量的生成效果。Stable Diffusion正是基于此架构构建的。

扩散过程在潜在空间中进行：

$$z_t = \sqrt{\bar{\alpha}_t}z_0 + \sqrt{1-\bar{\alpha}_t}\epsilon$$

其中$z_0$是图像的潜在表示，$\epsilon \sim \mathcal{N}(0, \mathbf{I})$是标准高斯噪声，$\bar{\alpha}_t = \prod_{s=1}^{t}(1-\beta_s)$是累积噪声系数。

#### 2.3.3 ControlNet条件控制

Zhang等人[22]在2023年提出的ControlNet是扩散模型条件控制的重要突破。ControlNet通过复制预训练扩散模型的编码器部分，并用零初始化的卷积层将其与原模型连接，实现了对生成过程的精确控制。

ControlNet的核心创新包括：

1. **零卷积设计**：$1\times1$卷积层的权重和偏置初始化为零，训练初期不影响原模型输出
2. **锁定预训练权重**：原模型的参数在训练过程中保持不变，保证了模型的稳定性
3. **多尺度控制注入**：在U-Net的各个尺度注入控制信号，实现细粒度的空间控制

ControlNet支持多种条件类型：
- Canny边缘：保持物体轮廓
- HED软边缘：保留更多细节
- 深度图：保持空间结构
- 法线图：保持表面细节
- 语义分割：控制语义区域
- 人体姿态：控制人物姿势

#### 2.3.4 RePaint图像补全

Lugmayr等人[23]在2022年提出的RePaint是扩散模型用于图像补全的开创性工作。该方法的核心创新是提出了跳跃式重采样机制：

在每个时间步$t$，首先使用$q(x_t|x_0)$给已知区域加噪：

$$x_t^{known} = \sqrt{\bar{\alpha}_t}x_0^{known} + \sqrt{1-\bar{\alpha}_t}\epsilon$$

然后将已知区域与生成区域融合：

$$x_t = m \odot x_t^{known} + (1-m) \odot x_t^{unknown}$$

其中$m$是二值掩码，1表示已知区域。

RePaint的关键创新是跳跃式重采样（jump resampling）：在去噪过程中，每隔若干步就向时间序列回跳，重新进行采样。这种策略使得模型有更多机会协调已知区域和生成区域的信息，从而产生更自然的边界。

时间步调度可以表示为：

$$T_{schedule} = \{t_T, t_{T-1}, ..., t_T, t_{T-1}, ...\}$$

这种重复采样的策略虽然增加了计算时间，但显著改善了补全边界的质量。

### 2.4 边缘检测技术

边缘检测在图像补全中起着重要的引导作用。传统的Canny边缘检测[24]虽然简单高效，但需要手动设置阈值参数。

Xie和Tu[25]在2015年提出的HED（Holistically-Nested Edge Detection）是首个端到端的深度学习边缘检测方法。HED使用多尺度的侧输出（side output）并通过深度监督学习，能够检测到不同粒度的边缘。相比Canny边缘检测，HED具有以下优势：

1. **自动化**：无需手动调整阈值参数
2. **鲁棒性**：对光照变化、噪声更加鲁棒
3. **语义感知**：能够检测到语义边界而非仅仅是像素级别的边缘
4. **软边缘输出**：输出边缘概率图，保留更多细节

在ControlNet框架下，HED软边缘控制特别适合图像补全任务，因为它能够保留更多的细节信息，使生成的内容与原图风格更加一致。

### 2.5 目标检测与分割

YOLO（You Only Look Once）系列[26]是最成功的实时目标检测算法之一。从2016年的YOLOv1到2024年的YOLOv11，该系列不断在速度和精度上取得突破。

在图像补全系统中引入目标检测技术可以实现：

1. **自动物体识别**：用户无需手动绘制掩码
2. **语义分割**：获得像素级的物体边界
3. **交互式编辑**：通过点击选择要移除的物体

YOLOv11-seg是最新的实例分割模型，在保持实时性能的同时提供了高质量的分割结果，非常适合交互式图像编辑应用。

### 2.6 研究现状总结与分析

综合以上文献分析，当前图像补全研究存在以下挑战：

1. **边界融合问题**：生成区域与已知区域的边界常常不够自然
2. **语义一致性**：补全内容有时与图像整体语义不协调
3. **可控性不足**：用户难以精确控制补全结果的内容和风格
4. **计算效率**：高质量补全方法往往计算成本较高

本研究针对上述问题，提出基于ControlNet的图像补全方案，结合HED边缘控制、RePaint重采样和平滑噪声过渡机制，旨在实现高质量、可控制、边界自然的图像补全效果。

---

## 三、研究内容与目标

### 3.1 研究内容

本研究的主要内容包括以下几个方面：

#### 3.1.1 基于ControlNet的图像补全框架设计

设计一套完整的图像补全系统框架，主要包括：

1. **预训练模型加载与配置**：加载Stable Diffusion 1.5基础模型和ControlNet HED控制模型
2. **图像预处理流水线**：图像缩放、归一化、潜在空间编码
3. **掩码处理机制**：掩码膨胀、羽化、平滑处理
4. **条件信号提取**：HED边缘检测与控制信号生成
5. **采样过程控制**：DDIM采样与掩码融合

核心数据流程：

```
输入图像 → VAE编码 → 潜在空间
     ↓
HED边缘检测 → 控制信号
     ↓
DDIM采样 + 掩码融合 → 补全结果
     ↓
VAE解码 → 输出图像
```

#### 3.1.2 平滑噪声过渡机制研究

针对补全边界的融合问题，本研究提出基于距离变换的平滑噪声过渡机制：

1. **距离图计算**：使用OpenCV的距离变换算法计算每个像素到掩码边界的距离

   $$D(x, y) = \min_{(x', y') \in \partial M} \sqrt{(x-x')^2 + (y-y')^2}$$

   其中$\partial M$表示掩码边界。

2. **噪声权重调节**：根据距离图调整DDIM采样过程中的噪声权重

   $$w(x, y) = e^{-\lambda \cdot D(x, y)} \cdot \gamma$$

   其中$\lambda$是衰减系数，$\gamma$是噪声系数。

3. **自适应噪声注入**：在DDIM的p_sample步骤中应用距离权重

   $$noise = \sigma_t \cdot \epsilon \cdot w$$

这种机制使得靠近掩码边界的区域获得更多的噪声调节，从而实现更平滑的过渡。

#### 3.1.3 RePaint重采样机制集成与优化

在ControlNet框架下集成RePaint的跳跃式重采样机制：

1. **跳跃时间步调度生成**

   ```python
   def get_schedule_jump(t_T, jump_length, jump_n_sample):
       times = []
       t = t_T
       while t >= 1:
           t = t - 1
           times.append(t)
           if jumps.get(t, 0) > 0:
               for _ in range(jump_length):
                   t = t + 1
                   times.append(t)
       return times
   ```

2. **DDPM采样步骤**：使用完整的DDPM后验分布采样

   $$p(x_{t-1}|x_t, x_0) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t, x_0, t), \sigma_t^2\mathbf{I})$$

   其中：

   $$\mu_\theta = \frac{\sqrt{\bar{\alpha}_{t-1}}\beta_t}{1-\bar{\alpha}_t}x_0 + \frac{\sqrt{\alpha_t}(1-\bar{\alpha}_{t-1})}{1-\bar{\alpha}_t}x_t$$

3. **条件化策略**：在每个时间步融合已知区域和生成区域

#### 3.1.4 交互式物体移除系统

开发基于Gradio的交互式图像补全界面，实现以下功能：

1. **图像上传与预处理**：支持常见图像格式，自动缩放至512×512
2. **YOLO物体检测**：使用YOLOv11-seg实时检测图像中的物体
3. **点击选择交互**：用户点击图像即可选择要移除的物体
4. **参数调节界面**：提供采样步数、CFG Scale、噪声参数等调节选项
5. **结果可视化**：同时显示补全结果和HED控制图

### 3.2 研究目标

#### 3.2.1 技术目标

1. 实现基于ControlNet的高质量图像补全系统，LPIPS指标达到0.1以下
2. 提出的平滑噪声过渡机制能够显著改善边界融合效果
3. RePaint重采样机制能够在边界质量和计算时间之间取得平衡
4. 交互式系统响应时间在10秒以内（使用CUDA加速）

#### 3.2.2 学术目标

1. 系统总结扩散模型在图像补全任务中的应用方法
2. 深入分析ControlNet条件控制对补全质量的影响
3. 对比不同采样策略（DDIM vs RePaint）的效果差异
4. 撰写高质量学术论文

---

## 四、研究方法与技术路线

### 4.1 总体技术框架

本研究的技术框架如下图所示：

```
┌─────────────────────────────────────────────────────────────────┐
│                    图像补全系统总体架构                           │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐  │
│  │  输入层  │ → │  检测层  │ → │  处理层  │ → │  输出层  │  │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘  │
│       │              │              │              │            │
│       ↓              ↓              ↓              ↓            │
│  ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐  │
│  │原始图像  │    │YOLO检测  │    │DDIM采样  │    │补全图像  │  │
│  │用户交互  │    │HED边缘   │    │掩码融合  │    │控制图   │  │
│  │参数配置  │    │掩码生成  │    │噪声控制  │    │状态信息  │  │
│  └──────────┘    └──────────┘    └──────────┘    └──────────┘  │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 4.2 核心算法

#### 4.2.1 DDIM采样算法

DDIM采样是扩散模型快速推理的核心算法。给定当前时间步$t$的潜在表示$x_t$，DDIM通过以下步骤预测$x_{t-1}$：

1. **噪声预测**：使用神经网络预测噪声

   $$\epsilon_\theta = \text{UNet}(x_t, t, c_{text}, c_{control})$$

2. **预测$x_0$**：

   $$\hat{x}_0 = \frac{x_t - \sqrt{1-\bar{\alpha}_t}\epsilon_\theta}{\sqrt{\bar{\alpha}_t}}$$

3. **计算方向向量**：

   $$d_t = \sqrt{1-\bar{\alpha}_{t-1}-\sigma_t^2} \cdot \epsilon_\theta$$

4. **采样$x_{t-1}$**：

   $$x_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\hat{x}_0 + d_t + \sigma_t\epsilon$$

其中$\sigma_t$控制采样的随机性：
- $\sigma_t = 0$：确定性采样（DDIM）
- $\sigma_t = \sqrt{(1-\bar{\alpha}_{t-1})/(1-\bar{\alpha}_t)}\sqrt{1-\bar{\alpha}_t/\bar{\alpha}_{t-1}}$：随机采样（DDPM）

#### 4.2.2 掩码融合策略

在每个采样步骤中，执行以下掩码融合操作：

```python
# 给原图添加噪声
x_orig_noisy = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise

# 融合已知区域和生成区域
x_t = mask * x_orig_noisy + (1 - mask) * x_t_generated
```

#### 4.2.3 Classifier-Free Guidance

使用Classifier-Free Guidance提升生成质量：

$$\epsilon_{guided} = \epsilon_{uncond} + w \cdot (\epsilon_{cond} - \epsilon_{uncond})$$

其中$w$是引导强度（CFG Scale），通常设置为7-12。

#### 4.2.4 SmoothDDIMSampler实现

本研究提出的SmoothDDIMSampler继承自DDIMSampler，增加了平滑噪声控制功能：

```python
class SmoothDDIMSampler(DDIMSampler):
    def set_smooth_params(self, mask_distance_map, noise_coef, noise_decay):
        self.mask_distance_map = mask_distance_map
        self.noise_coef = noise_coef
        self.noise_decay = noise_decay
    
    def p_sample_ddim(self, x, c, t, index, ...):
        # 基础DDIM采样
        pred_x0 = (x - sqrt_one_minus_at * e_t) / sqrt(a_t)
        dir_xt = sqrt(1 - a_prev - sigma_t**2) * e_t
        
        # 应用距离权重
        if self.mask_distance_map is not None:
            dist_map = F.interpolate(self.mask_distance_map, size=x.shape[2:])
            noise_weight = exp(-dist_map * self.noise_decay) * self.noise_coef
            noise = sigma_t * base_noise * temperature * noise_weight
        
        x_prev = sqrt(a_prev) * pred_x0 + dir_xt + noise
        return x_prev, pred_x0
```

### 4.3 技术路线

研究的技术路线分为以下阶段：

**阶段一：理论研究与环境搭建（第1-2周）**
- 深入学习扩散模型、ControlNet和RePaint的理论基础
- 搭建实验环境，配置PyTorch和CUDA
- 下载并测试预训练模型

**阶段二：基础框架实现（第3-5周）**
- 实现基本的图像补全流程
- 集成ControlNet HED控制
- 实现掩码处理和边缘检测

**阶段三：平滑噪声机制开发（第6-8周）**
- 实现距离变换计算
- 开发SmoothDDIMSampler
- 调试噪声参数

**阶段四：RePaint机制集成（第9-10周）**
- 实现跳跃时间步调度
- 集成RePaint采样逻辑
- 性能优化

**阶段五：交互系统开发（第11-12周）**
- 开发Gradio界面
- 集成YOLO检测
- 用户体验优化

**阶段六：实验与论文撰写（第13-16周）**
- 对比实验设计与执行
- 数据分析与可视化
- 论文撰写与修改

### 4.4 实验设计

#### 4.4.1 数据集

- **Places2**：大规模场景图像数据集，用于评估场景补全
- **CelebA-HQ**：高质量人脸数据集，用于评估人脸补全
- **ImageNet验证集**：通用图像，用于评估泛化能力

#### 4.4.2 评估指标

1. **LPIPS**（Learned Perceptual Image Patch Similarity）：感知相似度
2. **SSIM**（Structural Similarity Index）：结构相似性
3. **PSNR**（Peak Signal-to-Noise Ratio）：峰值信噪比
4. **FID**（Fréchet Inception Distance）：生成图像分布与真实分布的距离

#### 4.4.3 对比方法

- **传统方法**：Telea、Navier-Stokes
- **GAN方法**：DeepFill v2、EdgeConnect
- **扩散方法**：Stable Diffusion Inpainting、RePaint
- **消融实验**：评估各组件的贡献

---

## 五、论文框架结构

### 拟定论文目录

```
第一章 绪论
  1.1 研究背景与意义
  1.2 国内外研究现状
    1.2.1 传统图像补全方法
    1.2.2 基于深度学习的方法
    1.2.3 基于扩散模型的方法
  1.3 研究内容与创新点
  1.4 论文组织结构

第二章 相关理论基础
  2.1 扩散模型理论
    2.1.1 DDPM原理
    2.1.2 DDIM加速采样
    2.1.3 潜在扩散模型
  2.2 ControlNet条件控制
    2.2.1 网络结构
    2.2.2 零卷积设计
    2.2.3 条件类型
  2.3 RePaint重采样机制
  2.4 边缘检测与目标分割

第三章 基于ControlNet的图像补全框架
  3.1 系统总体架构
  3.2 图像预处理模块
  3.3 HED边缘检测模块
  3.4 掩码处理策略
  3.5 DDIM采样与掩码融合

第四章 平滑噪声过渡机制
  4.1 边界融合问题分析
  4.2 距离变换计算
  4.3 噪声权重调节策略
  4.4 SmoothDDIMSampler实现

第五章 RePaint重采样集成
  5.1 跳跃时间步调度
  5.2 DDPM采样步骤
  5.3 ControlNet条件化策略
  5.4 参数调优分析

第六章 实验与分析
  6.1 实验设置
    6.1.1 数据集
    6.1.2 评估指标
    6.1.3 实现细节
  6.2 对比实验
  6.3 消融实验
  6.4 用户研究
  6.5 结果分析

第七章 总结与展望
  7.1 研究总结
  7.2 创新点
  7.3 不足与展望

参考文献

致谢
```

---

## 六、研究计划与进度安排

| 阶段 | 时间 | 主要工作内容 | 预期成果 |
|------|------|-------------|---------|
| 第一阶段 | 第1-2周 | 文献调研、理论学习 | 完成综述、掌握理论基础 |
| 第二阶段 | 第3-5周 | 基础框架实现 | 基本补全功能可用 |
| 第三阶段 | 第6-8周 | 平滑噪声机制开发 | SmoothDDIMSampler完成 |
| 第四阶段 | 第9-10周 | RePaint集成 | 重采样功能完成 |
| 第五阶段 | 第11-12周 | 交互系统开发 | Gradio界面完成 |
| 第六阶段 | 第13-14周 | 实验与分析 | 完成所有实验 |
| 第七阶段 | 第15-16周 | 论文撰写 | 完成初稿 |
| 第八阶段 | 第17-18周 | 论文修改 | 定稿提交 |

---

## 七、可行性分析

### 7.1 技术可行性

1. **成熟的基础模型**：Stable Diffusion和ControlNet都是经过大规模验证的开源模型
2. **完善的开发工具**：PyTorch、Gradio等框架提供了良好的开发支持
3. **丰富的参考资料**：相关论文和开源项目提供了充分的参考

### 7.2 资源可行性

1. **计算资源**：具备NVIDIA GPU支持CUDA加速
2. **数据资源**：公开数据集足够支持实验需求
3. **时间资源**：研究计划合理，时间安排充足

### 7.3 预期困难与解决方案

| 预期困难 | 解决方案 |
|---------|---------|
| 模型加载内存不足 | 使用半精度推理、模型分割加载 |
| 边界融合效果不理想 | 调节噪声参数、增加羽化处理 |
| RePaint计算时间过长 | 优化参数配置、使用快速模式 |
| 用户界面响应慢 | 异步处理、进度提示 |

---

# 第二部分：文献综述

## 一、图像补全技术概述

图像补全（Image Inpainting）是计算机视觉领域的重要研究方向，其目标是根据图像的已知区域信息，自动推断并填充缺失或损坏的区域。这项技术最早可追溯到艺术修复领域，艺术修复师通过专业技能恢复损坏的艺术作品。随着数字图像处理技术的发展，自动化的图像补全方法逐渐成为研究热点。

### 1.1 问题定义

给定一幅图像$I$和一个二值掩码$M$（其中$M=1$表示已知区域，$M=0$表示缺失区域），图像补全的目标是生成一幅完整的图像$\hat{I}$，使得：

1. 已知区域保持不变：$\hat{I} \cdot M = I \cdot M$
2. 缺失区域被合理填充，与已知区域在视觉上协调一致

### 1.2 技术挑战

图像补全面临以下主要挑战：

1. **语义理解**：需要理解图像的高层语义信息，才能生成符合上下文的内容
2. **纹理合成**：需要生成与周围区域一致的纹理细节
3. **结构保持**：需要保持物体边缘、轮廓等结构的连续性
4. **多样性**：对于同一输入可能存在多个合理的补全结果

---

## 二、传统图像补全方法

### 2.1 基于扩散的方法

#### 2.1.1 BSCB算法

Bertalmio等人[1]在2000年SIGGRAPH会议上发表的工作是图像补全领域的开创性研究。该方法基于偏微分方程（PDE）的各向异性扩散思想，沿着等照度线方向将已知区域的信息传播到缺失区域。

BSCB算法的核心方程为：

$$\frac{\partial I}{\partial t} = \nabla^\perp I \cdot \nabla(\Delta I)$$

其中$\nabla^\perp I$表示垂直于梯度方向的向量，$\Delta I$表示拉普拉斯算子。这个方程实现了沿着图像等值线方向的平滑扩散。

该方法的优点是能够较好地保持边缘的连续性，但主要适用于小面积的缺失区域。

#### 2.1.2 快速行进方法

Telea[2]在2004年提出了基于快速行进算法的图像修复方法。该方法按照距离掩码边界由近及远的顺序逐像素进行填充，每个像素的值由其已知邻域的加权平均决定：

$$I(p) = \frac{\sum_{q \in B_\epsilon(p)} w(p,q) \cdot I(q)}{\sum_{q \in B_\epsilon(p)} w(p,q)}$$

其中权重$w(p,q)$考虑了方向、距离和边界因素。该方法计算效率高，是OpenCV中cv2.inpaint函数的默认实现之一。

### 2.2 基于样本的方法

#### 2.2.1 Criminisi算法

Criminisi等人[3]在2004年提出的基于样本的图像补全算法是该领域最有影响力的工作之一。该方法的核心创新是引入了优先级机制，优先填充具有明显结构特征的边界像素。

优先级定义为：

$$P(p) = C(p) \cdot D(p)$$

其中$C(p)$是置信度项，$D(p)$是数据项。置信度项考虑已填充像素的可靠性，数据项考虑边缘的强度。

算法流程：
1. 识别填充边界上优先级最高的像素$p$
2. 以$p$为中心提取patch
3. 在已知区域搜索最相似的patch
4. 复制匹配patch的像素值
5. 更新置信度，重复直到填充完成

#### 2.2.2 PatchMatch

Barnes等人[4]在2009年提出的PatchMatch算法极大地加速了patch搜索过程。该算法基于一个关键观察：好的匹配往往在空间上聚集。

PatchMatch的核心包括三个步骤：
1. **初始化**：随机初始化匹配位置
2. **传播**：检查邻居的匹配是否更好
3. **随机搜索**：在当前最佳匹配周围随机搜索

通过迭代这三个步骤，PatchMatch能够在亚线性时间内找到近似最优匹配。

---

## 三、基于深度学习的图像补全

### 3.1 早期深度学习方法

#### 3.1.1 Context Encoder

Pathak等人[5]在2016年CVPR会议上发表的Context Encoder是将深度学习应用于图像补全的开创性工作。该方法采用编码器-解码器结构，编码器将带有缺失区域的图像编码为特征向量，解码器从特征向量重建完整图像。

损失函数包括两部分：

$$\mathcal{L} = \mathcal{L}_{rec} + \lambda \mathcal{L}_{adv}$$

其中重建损失$\mathcal{L}_{rec}$使用L2距离，对抗损失$\mathcal{L}_{adv}$使用GAN的判别器损失。对抗损失的引入显著提升了生成图像的锐度。

#### 3.1.2 全局和局部一致性

Iizuka等人[6]在2017年提出了同时保证全局语义一致性和局部纹理质量的方法。创新点是使用两个判别器：

1. **全局判别器**：输入完整图像，判断整体语义一致性
2. **局部判别器**：输入修复区域的patch，判断局部质量

这种设计使得模型既能生成语义合理的内容，又能保持局部细节的质量。

### 3.2 卷积改进方法

#### 3.2.1 部分卷积

Liu等人[7]在2018年ECCV会议上提出的部分卷积（Partial Convolution）专门针对不规则掩码的图像补全问题。核心思想是在卷积操作中只使用有效（已知）像素的特征：

$$x' = \begin{cases}
W^T(X \odot M)\frac{sum(\mathbf{1})}{sum(M)} + b, & \text{if } sum(M) > 0 \\
0, & \text{otherwise}
\end{cases}$$

同时，掩码也通过以下规则更新：

$$m' = \begin{cases}
1, & \text{if } sum(M) > 0 \\
0, & \text{otherwise}
\end{cases}$$

这种设计避免了缺失区域的无效特征对结果的影响。

#### 3.2.2 门控卷积

Yu等人[8]在2019年ICCV会议上提出的门控卷积（Gated Convolution）是部分卷积的改进版本。与硬性的二值掩码不同，门控卷积学习一个软门控：

$$G = \sigma(W_g * X)$$
$$F = \phi(W_f * X)$$
$$O = G \odot F$$

其中$\sigma$是sigmoid激活函数，$\phi$是特征激活函数（如LeakyReLU）。软门控允许模型自适应地学习哪些特征应该被保留或抑制。

### 3.3 注意力机制

#### 3.3.1 上下文注意力

Yu等人[14]在2018年提出的DeepFill方法引入了上下文注意力机制。该机制允许模型从图像的远距离已知区域借用相关特征，特别适合处理具有重复纹理的图像。

上下文注意力的计算过程：
1. 将已知区域划分为patches
2. 计算缺失区域patch与已知区域patches的相似度
3. 使用softmax归一化得到注意力权重
4. 加权聚合已知区域的特征

#### 3.3.2 多尺度注意力

Yi等人[27]提出的多尺度注意力机制在不同尺度的特征图上应用注意力，能够更好地捕获不同粒度的语义信息。

### 3.4 两阶段方法

#### 3.4.1 EdgeConnect

Nazeri等人[16]在2019年提出的EdgeConnect采用边缘优先的两阶段策略：

**第一阶段：边缘预测**
- 使用边缘生成网络预测缺失区域的边缘
- 输入：不完整的边缘图
- 输出：完整的边缘图

**第二阶段：图像补全**
- 以预测的边缘为额外条件
- 输入：不完整图像 + 完整边缘图
- 输出：完整图像

这种策略将结构恢复和纹理合成分离，取得了更好的效果。

### 3.5 基于Transformer的方法

#### 3.5.1 ICT

Dong等人[11]在2022年CVPR会议上提出的ICT（Incremental Completion Transformer）结合了CNN和Transformer的优势：

- **CNN分支**：提取局部纹理特征
- **Transformer分支**：建模全局语义关系
- **增量补全**：从粗糙到精细逐步生成

ICT在多个benchmark上取得了当时最优的效果。

---

## 四、扩散模型基础理论

### 4.1 去噪扩散概率模型（DDPM）

Ho等人[19]在2020年NeurIPS会议上提出的DDPM奠定了现代扩散模型的基础。

#### 4.1.1 前向扩散过程

前向过程逐步向数据添加高斯噪声：

$$q(x_t|x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t}x_{t-1}, \beta_t\mathbf{I})$$

通过重参数化，可以直接从$x_0$采样任意时间步$t$的$x_t$：

$$q(x_t|x_0) = \mathcal{N}(x_t; \sqrt{\bar{\alpha}_t}x_0, (1-\bar{\alpha}_t)\mathbf{I})$$

其中$\bar{\alpha}_t = \prod_{s=1}^{t}(1-\beta_s)$。

#### 4.1.2 逆向去噪过程

逆向过程学习从噪声恢复数据：

$$p_\theta(x_{t-1}|x_t) = \mathcal{N}(x_{t-1}; \mu_\theta(x_t, t), \sigma_t^2\mathbf{I})$$

均值$\mu_\theta$可以参数化为预测噪声$\epsilon_\theta$：

$$\mu_\theta(x_t, t) = \frac{1}{\sqrt{\alpha_t}}\left(x_t - \frac{\beta_t}{\sqrt{1-\bar{\alpha}_t}}\epsilon_\theta(x_t, t)\right)$$

#### 4.1.3 训练目标

简化的训练目标是最小化预测噪声和真实噪声的MSE：

$$\mathcal{L}_{simple} = \mathbb{E}_{x_0, \epsilon, t}\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]$$

### 4.2 去噪扩散隐式模型（DDIM）

Song等人[20]在2021年ICLR会议上提出的DDIM通过非马尔可夫采样显著加速推理。

#### 4.2.1 非马尔可夫过程

DDIM定义了一个非马尔可夫的前向过程，但保持边际分布$q(x_t|x_0)$与DDPM相同。这使得逆向过程可以使用更大的时间步长。

#### 4.2.2 采样公式

DDIM的采样公式为：

$$x_{t-1} = \sqrt{\bar{\alpha}_{t-1}}\left(\frac{x_t - \sqrt{1-\bar{\alpha}_t}\epsilon_\theta}{\sqrt{\bar{\alpha}_t}}\right) + \sqrt{1-\bar{\alpha}_{t-1}-\sigma_t^2}\epsilon_\theta + \sigma_t\epsilon$$

当$\sigma_t = 0$时，采样过程是完全确定的，即DDIM模式。

### 4.3 潜在扩散模型（LDM）

Rombach等人[21]在2022年CVPR会议上提出的LDM将扩散过程移至潜在空间。

#### 4.3.1 架构设计

LDM包含三个主要组件：
1. **VAE编码器**：将图像$x$编码为潜在表示$z = E(x)$
2. **扩散模型**：在潜在空间进行扩散和去噪
3. **VAE解码器**：将潜在表示解码为图像$\hat{x} = D(z)$

这种设计显著降低了计算成本，因为潜在空间的维度远小于像素空间。

#### 4.3.2 条件生成

LDM支持多种条件类型：
- **文本条件**：使用CLIP文本编码器编码文本提示
- **图像条件**：通过cross-attention注入图像特征
- **其他条件**：类别标签、边界框等

---

## 五、ControlNet条件控制技术

### 5.1 ControlNet架构

Zhang等人[22]在2023年ICCV会议上提出的ControlNet实现了对扩散模型的精确空间控制。

#### 5.1.1 网络结构

ControlNet复制了预训练扩散模型的编码器部分，形成一个"trainable copy"。两个分支通过零初始化的卷积层连接。

关键设计：
1. **锁定原模型**：预训练权重保持不变
2. **零卷积**：$1\times1$卷积，初始权重和偏置为零
3. **多尺度注入**：在U-Net的各个尺度注入控制信号

#### 5.1.2 零卷积的作用

零卷积的设计使得：
- 训练初期：ControlNet的输出为零，不影响原模型
- 训练过程中：ControlNet逐渐学习条件控制能力
- 训练完成后：实现精确的条件控制

这种渐进式的训练策略保证了模型的稳定性。

### 5.2 条件类型

ControlNet支持多种条件类型，每种对应不同的应用场景：

#### 5.2.1 Canny边缘

使用Canny边缘检测算法[24]提取图像边缘。适合保持物体轮廓的场景，但需要手动设置阈值参数。

#### 5.2.2 HED软边缘

使用HED神经网络[25]提取边缘。相比Canny：
- 自动化程度高
- 输出软边缘（概率图）
- 保留更多细节

#### 5.2.3 深度图

使用MiDaS[28]或其他深度估计网络提取深度图。适合保持空间结构和3D几何关系。

#### 5.2.4 语义分割

使用语义分割网络提取语义标签。适合场景编辑和语义控制。

#### 5.2.5 人体姿态

使用OpenPose[29]提取人体关键点。适合人物图像生成和编辑。

### 5.3 ControlNet在图像补全中的应用

在图像补全场景下，ControlNet提供了以下优势：

1. **结构保持**：通过边缘/深度控制保持结构连续性
2. **风格一致**：条件控制帮助生成与原图风格一致的内容
3. **语义理解**：结合文本提示理解补全需求
4. **多条件组合**：可以同时使用多个控制条件

---

## 六、RePaint图像补全方法

### 6.1 RePaint核心思想

Lugmayr等人[23]在2022年CVPR会议上提出的RePaint是扩散模型用于图像补全的开创性工作。

#### 6.1.1 基本采样策略

在标准的扩散采样过程中，每个时间步执行以下操作：

1. 给已知区域加噪声：$x_t^{known} = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon$
2. 融合：$x_t = m \odot x_t^{known} + (1-m) \odot x_t^{unknown}$
3. 去噪一步

#### 6.1.2 问题分析

基本策略存在的问题：
- 已知区域和生成区域的信息不够协调
- 边界处可能出现不自然的过渡

### 6.2 跳跃式重采样

RePaint的核心创新是跳跃式重采样（jump resampling）。

#### 6.2.1 时间步调度

传统DDPM的时间步序列：
$$[T, T-1, T-2, ..., 2, 1, 0]$$

RePaint的跳跃时间步序列：
$$[T, T-1, T, T-1, T-2, T-1, T-2, ...]$$

即在某些时间步，不是继续前进，而是向后跳跃，重新进行采样。

#### 6.2.2 重采样机制

跳跃重采样的直觉：
1. 生成区域的信息需要多次机会与已知区域协调
2. 每次重采样，模型都能根据当前的已知-生成融合状态调整生成内容
3. 多次迭代后，边界融合更加自然

#### 6.2.3 参数设置

关键参数：
- $T$：总时间步数
- $j$：跳跃长度（jump_length）
- $r$：跳跃重采样次数（jump_n_sample）

实际步数约为：$T + (T/j) \times r \times j$

### 6.3 RePaint的优缺点

#### 优点
1. 最自然的边界融合效果
2. 不需要额外训练
3. 可以与预训练扩散模型直接结合

#### 缺点
1. 计算时间长（比DDIM慢5-10倍）
2. 不直接支持条件控制
3. 参数调优复杂

---

## 七、目标检测与实例分割技术

### 7.1 YOLO系列发展

YOLO（You Only Look Once）系列是目标检测领域最成功的实时算法之一。

#### 7.1.1 YOLOv1-v5

- **YOLOv1**[26]（2016）：首次实现端到端的实时目标检测
- **YOLOv2**（2017）：引入Batch Normalization、锚框等
- **YOLOv3**（2018）：多尺度检测、特征金字塔
- **YOLOv4**（2020）：CSPNet、Mish激活、数据增强
- **YOLOv5**（2020）：工程优化、自动锚框学习

#### 7.1.2 YOLOv8-v11

- **YOLOv8**（2023）：Anchor-free设计、C2f模块
- **YOLOv11**（2024）：更高的精度-速度平衡

### 7.2 实例分割

YOLO-Seg模型在目标检测的基础上添加了分割头，能够输出像素级的实例掩码。这为交互式图像编辑提供了便利：

1. 用户点击图像上的某个点
2. YOLO检测该点所属的物体
3. 返回该物体的实例掩码
4. 使用掩码进行图像补全

---

## 八、边缘检测技术

### 8.1 传统边缘检测

#### 8.1.1 Canny边缘检测

Canny[24]在1986年提出的边缘检测算法包括以下步骤：
1. 高斯滤波降噪
2. 计算梯度幅值和方向
3. 非极大值抑制
4. 双阈值检测
5. 边缘连接

Canny算法简单高效，但需要手动设置高低阈值参数。

### 8.2 深度学习边缘检测

#### 8.2.1 HED

Xie和Tu[25]在2015年ICCV会议上提出的HED（Holistically-Nested Edge Detection）是首个端到端的深度学习边缘检测方法。

关键创新：
1. **多尺度侧输出**：在VGG网络的多个尺度提取边缘预测
2. **深度监督**：对每个侧输出都计算损失
3. **融合层**：学习融合多尺度预测

HED的优势：
- 无需手动调参
- 检测语义边界
- 对噪声和光照变化鲁棒
- 输出软边缘概率图

---

## 九、图像质量评估指标

### 9.1 传统指标

#### 9.1.1 PSNR

峰值信噪比（Peak Signal-to-Noise Ratio）：

$$PSNR = 10 \cdot \log_{10}\left(\frac{MAX^2}{MSE}\right)$$

其中$MAX$是像素最大值（通常为255），$MSE$是均方误差。PSNR越高表示图像质量越好，但与人类感知不完全一致。

#### 9.1.2 SSIM

结构相似性指数（Structural Similarity Index）[30]：

$$SSIM(x, y) = \frac{(2\mu_x\mu_y + c_1)(2\sigma_{xy} + c_2)}{(\mu_x^2 + \mu_y^2 + c_1)(\sigma_x^2 + \sigma_y^2 + c_2)}$$

SSIM从亮度、对比度和结构三个方面评估图像相似性，更接近人类感知。

### 9.2 感知指标

#### 9.2.1 LPIPS

学习感知图像块相似性（Learned Perceptual Image Patch Similarity）[31]：

$$LPIPS = \sum_l \frac{1}{H_lW_l}\sum_{h,w}\|w_l \odot (\hat{y}^l_{hw} - y^l_{hw})\|_2^2$$

其中$\hat{y}^l$和$y^l$是预训练网络（如VGG、AlexNet）第$l$层的特征。LPIPS更好地反映了人类对图像差异的感知。

#### 9.2.2 FID

Fréchet Inception Distance[32]评估生成图像集合与真实图像集合的分布差异：

$$FID = \|\mu_r - \mu_g\|^2 + Tr(\Sigma_r + \Sigma_g - 2(\Sigma_r\Sigma_g)^{1/2})$$

FID越低表示生成图像的分布越接近真实图像。

---

## 十、研究趋势与展望

### 10.1 当前研究热点

1. **多模态条件控制**：结合文本、图像、音频等多种条件
2. **高分辨率生成**：突破分辨率限制，生成更高质量图像
3. **视频补全**：将图像补全技术扩展到视频领域
4. **3D感知补全**：考虑3D几何信息的图像补全
5. **交互式编辑**：更自然的人机交互方式

### 10.2 未来发展方向

1. **统一框架**：将各种条件控制统一到一个框架
2. **效率提升**：在保持质量的同时大幅减少计算时间
3. **可控性增强**：更精细的语义控制能力
4. **真实性保证**：避免生成错误或有害内容
5. **跨模态应用**：文本指导的图像编辑、语音描述补全等

---

## 参考文献

[1] Bertalmio M, Sapiro G, Caselles V, et al. Image inpainting[C]//Proceedings of ACM SIGGRAPH. ACM, 2000: 417-424.

[2] Telea A. An image inpainting technique based on the fast marching method[J]. Journal of Graphics Tools, 2004, 9(1): 23-34.

[3] Criminisi A, Pérez P, Toyama K. Region filling and object removal by exemplar-based image inpainting[J]. IEEE Transactions on Image Processing, 2004, 13(9): 1200-1212.

[4] Barnes C, Shechtman E, Finkelstein A, et al. PatchMatch: A randomized correspondence algorithm for structural image editing[J]. ACM Transactions on Graphics, 2009, 28(3): 1-11.

[5] Pathak D, Krahenbuhl P, Donahue J, et al. Context encoders: Feature learning by inpainting[C]//IEEE Conference on Computer Vision and Pattern Recognition. 2016: 2536-2544.

[6] Iizuka S, Simo-Serra E, Ishikawa H. Globally and locally consistent image completion[J]. ACM Transactions on Graphics, 2017, 36(4): 1-14.

[7] Liu G, Reda F A, Shih K J, et al. Image inpainting for irregular holes using partial convolutions[C]//European Conference on Computer Vision. Springer, 2018: 85-100.

[8] Yu J, Lin Z, Yang J, et al. Free-form image inpainting with gated convolution[C]//IEEE/CVF International Conference on Computer Vision. 2019: 4471-4480.

[9] Wan Z, Zhang B, Chen D, et al. High-fidelity GAN inversion for image attribute editing[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2021: 11379-11388.

[10] Zheng C, Cham T J, Cai J. TFill: Image completion via a transformer-based architecture[J]. arXiv preprint arXiv:2104.00845, 2021.

[11] Dong Q, Chen G, Xu C, et al. Incremental transformer structure enhanced image inpainting with masking positional encoding[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2022: 11358-11368.

[12] Goodfellow I, Pouget-Abadie J, Mirza M, et al. Generative adversarial nets[C]//Advances in Neural Information Processing Systems. 2014: 2672-2680.

[13] Yeh R A, Chen C, Lim T Y, et al. Semantic image inpainting with deep generative models[C]//IEEE Conference on Computer Vision and Pattern Recognition. 2017: 5485-5493.

[14] Yu J, Lin Z, Yang J, et al. Generative image inpainting with contextual attention[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2018: 5505-5514.

[15] Yu J, Lin Z, Yang J, et al. Free-form image inpainting with gated convolution[C]//IEEE/CVF International Conference on Computer Vision. 2019: 4471-4480.

[16] Nazeri K, Ng E, Joseph T, et al. EdgeConnect: Structure guided image inpainting using edge prediction[C]//IEEE/CVF International Conference on Computer Vision Workshops. 2019: 3265-3274.

[17] Zeng Y, Fu J, Chao H, et al. Learning pyramid-context encoder network for high-quality image inpainting[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2019: 1486-1494.

[18] Sohl-Dickstein J, Weiss E, Maheswaranathan N, et al. Deep unsupervised learning using nonequilibrium thermodynamics[C]//International Conference on Machine Learning. PMLR, 2015: 2256-2265.

[19] Ho J, Jain A, Abbeel P. Denoising diffusion probabilistic models[C]//Advances in Neural Information Processing Systems. 2020: 6840-6851.

[20] Song J, Meng C, Ermon S. Denoising diffusion implicit models[C]//International Conference on Learning Representations. 2021.

[21] Rombach R, Blattmann A, Lorenz D, et al. High-resolution image synthesis with latent diffusion models[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2022: 10684-10695.

[22] Zhang L, Rao A, Agrawala M. Adding conditional control to text-to-image diffusion models[C]//IEEE/CVF International Conference on Computer Vision. 2023: 3836-3847.

[23] Lugmayr A, Danelljan M, Romero A, et al. RePaint: Inpainting using denoising diffusion probabilistic models[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2022: 11461-11471.

[24] Canny J. A computational approach to edge detection[J]. IEEE Transactions on Pattern Analysis and Machine Intelligence, 1986, 8(6): 679-698.

[25] Xie S, Tu Z. Holistically-nested edge detection[C]//IEEE International Conference on Computer Vision. 2015: 1395-1403.

[26] Redmon J, Divvala S, Girshick R, et al. You only look once: Unified, real-time object detection[C]//IEEE Conference on Computer Vision and Pattern Recognition. 2016: 779-788.

[27] Yi Z, Tang Q, Azizi S, et al. Contextual residual aggregation for ultra high-resolution image inpainting[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2020: 7508-7517.

[28] Ranftl R, Bochkovskiy A, Koltun V. Vision transformers for dense prediction[C]//IEEE/CVF International Conference on Computer Vision. 2021: 12179-12188.

[29] Cao Z, Simon T, Wei S E, et al. Realtime multi-person 2D pose estimation using part affinity fields[C]//IEEE Conference on Computer Vision and Pattern Recognition. 2017: 7291-7299.

[30] Wang Z, Bovik A C, Sheikh H R, et al. Image quality assessment: from error visibility to structural similarity[J]. IEEE Transactions on Image Processing, 2004, 13(4): 600-612.

[31] Zhang R, Isola P, Efros A A, et al. The unreasonable effectiveness of deep features as a perceptual metric[C]//IEEE Conference on Computer Vision and Pattern Recognition. 2018: 586-595.

[32] Heusel M, Ramsauer H, Unterthiner T, et al. GANs trained by a two time-scale update rule converge to a local nash equilibrium[C]//Advances in Neural Information Processing Systems. 2017: 6626-6637.

[33] Dhariwal P, Nichol A. Diffusion models beat GANs on image synthesis[C]//Advances in Neural Information Processing Systems. 2021: 8780-8794.

[34] Nichol A Q, Dhariwal P. Improved denoising diffusion probabilistic models[C]//International Conference on Machine Learning. PMLR, 2021: 8162-8171.

[35] Saharia C, Ho J, Chan W, et al. Palette: Image-to-image diffusion models[C]//ACM SIGGRAPH 2022 Conference Proceedings. 2022: 1-10.

[36] Meng C, He Y, Song Y, et al. SDEdit: Guided image synthesis and editing with stochastic differential equations[C]//International Conference on Learning Representations. 2022.

[37] Brooks T, Holynski A, Efros A A. InstructPix2Pix: Learning to follow image editing instructions[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2023: 18392-18402.

[38] Hertz A, Mokady R, Tenenbaum J, et al. Prompt-to-prompt image editing with cross attention control[C]//International Conference on Learning Representations. 2023.

[39] Couairon G, Verbeek J, Schwenk H, et al. DiffEdit: Diffusion-based semantic image editing with mask guidance[C]//International Conference on Learning Representations. 2023.

[40] Avrahami O, Lischinski D, Fried O. Blended diffusion for text-driven editing of natural images[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2022: 18208-18218.

[41] Kawar B, Zada S, Lang O, et al. Imagic: Text-based real image editing with diffusion models[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2023: 6007-6017.

[42] Ruiz N, Li Y, Jampani V, et al. DreamBooth: Fine tuning text-to-image diffusion models for subject-driven generation[C]//IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2023: 22500-22510.

---

## 附录：符号说明

| 符号 | 含义 |
|------|------|
| $x_0$ | 原始图像/数据 |
| $x_t$ | 时间步$t$的噪声图像 |
| $\epsilon$ | 标准高斯噪声 |
| $\beta_t$ | 噪声调度参数 |
| $\alpha_t$ | $1-\beta_t$ |
| $\bar{\alpha}_t$ | $\prod_{s=1}^{t}\alpha_s$ |
| $\epsilon_\theta$ | 噪声预测网络 |
| $m$ | 二值掩码 |
| $c$ | 条件信号 |
| $w$ | CFG引导强度 |

---

**文献综述撰写日期**：2025年12月

**字数统计**：约15000字

