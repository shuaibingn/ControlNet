# ControlNet with RePaint Resampling

## 📖 简介

本项目在 ControlNet 的基础上集成了 **RePaint 论文** 中的重采样机制，用于实现高质量的图像修复 (Image Inpainting)。

RePaint 通过**跳跃式的时间步调度**来改善生成区域与已知区域的和谐性，从而获得更自然的修复边界。

## 🆚 对比

| 特性 | 标准 DDIM | RePaint 重采样 |
|------|----------|---------------|
| 采样方式 | 单向去噪 | 跳跃式重采样 |
| 边界质量 | 一般 | 优秀 |
| 采样速度 | 快 | 慢 (约 2-5倍时间) |
| 适用场景 | 快速原型 | 高质量修复 |

## 🚀 快速开始

### 方法 1: 使用 Gradio 界面

```bash
python gradio_repaint_inpainting.py
```

在界面中：
1. 上传要修复的图像
2. 上传掩码图像（黑色=修复区域，白色=保留区域）
3. 勾选 "启用 RePaint 重采样"
4. 调整参数后点击运行

### 方法 2: 在代码中使用

```python
from cldm.model import create_model, load_state_dict
from cldm.ddim_hacked import DDIMSampler
import torch

# 加载模型
model = create_model('./models/cldm_v15.yaml').cpu()
model.load_state_dict(load_state_dict('./models/control_sd15_canny.pth', location='cuda'))
model = model.cuda()

# 创建采样器
sampler = DDIMSampler(model)

# 准备数据
# x0: 原始图像 (B, C, H, W) 范围 [-1, 1]
# mask: 掩码 (B, C, H, W) 1=保留, 0=修复
# conditioning: 条件信息

# 使用 RePaint 重采样
samples, intermediates = sampler.sample_with_repaint(
    S=250,                              # 总时间步
    batch_size=1,
    shape=(3, 256, 256),
    conditioning=conditioning,
    mask=mask,                          # 1=保留, 0=修复
    x0=x0,                              # 原始图像
    jump_length=10,                     # 跳跃长度
    jump_n_sample=10,                   # 重采样次数
    unconditional_guidance_scale=9.0,   # CFG scale
    eta=0.0
)
```

### 方法 3: 对比测试

```python
# 标准 DDIM
samples_ddim, _ = sampler.sample(
    S=50,
    batch_size=1,
    shape=shape,
    conditioning=cond,
    mask=mask,
    x0=x0,
    unconditional_guidance_scale=9.0
)

# RePaint 重采样
samples_repaint, _ = sampler.sample_with_repaint(
    S=50,
    batch_size=1,
    shape=shape,
    conditioning=cond,
    mask=mask,
    x0=x0,
    jump_length=10,
    jump_n_sample=10,
    unconditional_guidance_scale=9.0
)
```

## ⚙️ 参数说明

### RePaint 专用参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `jump_length` | 10 | 跳跃长度，控制每隔多少步进行一次跳跃重采样 |
| `jump_n_sample` | 10 | 跳跃重采样次数，每次跳跃时重复采样的次数 |
| `n_sample` | 1 | 基本重采样次数（通常设为1） |
| `start_resampling` | 100000000 | 开始重采样的时间步阈值（默认从头开始） |

### 时间步计算

实际采样步数约为：

```
总步数 ≈ S + (S / jump_length) × jump_n_sample × jump_length
```

例如：
- `S=250, jump_length=10, jump_n_sample=10`: 约 **2750 步**
- `S=50, jump_length=20, jump_n_sample=5`: 约 **300 步**

### 参数推荐

| 场景 | S | jump_length | jump_n_sample | 预计步数 | 预计时间 |
|------|---|-------------|---------------|----------|----------|
| **高质量** (RePaint 论文) | 250 | 10 | 10 | ~2750 | ~5-10分钟 |
| **平衡** | 100 | 10 | 5 | ~600 | ~2-3分钟 |
| **快速测试** | 50 | 20 | 5 | ~300 | ~1分钟 |
| **标准 DDIM** | 50 | - | - | 50 | ~10秒 |

## 🔬 技术细节

### 重采样机制

RePaint 的核心思想是通过"跳跃"来让模型多次优化边界：

```
时间步序列示例:
标准 DDIM: [49, 48, 47, 46, 45, 44, ...]
RePaint:   [49, 48, 49, 48, 47, 48, 47, 46, 47, 46, 45, ...]
           ↑       ↑       ↑       ↑       ↑
           去噪    跳回    再去噪  跳回    再去噪
```

### 条件化策略

在每个时间步 t，RePaint 会：

1. **给已知区域加噪**：
   ```python
   gt_noisy = sqrt(alpha_t) * gt + sqrt(1-alpha_t) * noise
   ```

2. **融合**：
   ```python
   x_t = mask * gt_noisy + (1 - mask) * x_generated
   ```

3. **去噪一步**：
   ```python
   x_{t-1} = DDPM_step(x_t)
   ```

4. **可能跳回**：
   ```python
   if should_jump:
       x_t = add_noise(x_{t-1})  # 跳回更高噪声
   ```

## 📊 实验结果

### 边界质量对比

| 方法 | 边界平滑度 | 内容一致性 | 速度 |
|------|-----------|-----------|------|
| 标准 DDIM | ⭐⭐⭐ | ⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| RePaint | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ | ⭐⭐ |

### 适用场景

**推荐使用 RePaint 的场景：**
- ✅ 大面积修复
- ✅ 复杂边界修复
- ✅ 需要高质量结果
- ✅ 极端情况（如隔行遮挡）

**推荐使用标准 DDIM 的场景：**
- ✅ 小面积修复
- ✅ 快速迭代测试
- ✅ 实时应用
- ✅ 资源受限环境

## 🛠️ API 参考

### `sample_with_repaint()`

```python
def sample_with_repaint(
    self,
    S: int,                                    # 时间步数
    batch_size: int,
    shape: tuple,                              # (C, H, W)
    conditioning=None,                         # 条件信息
    mask=None,                                 # 掩码 (1=保留, 0=修复)
    x0=None,                                   # 原始图像
    x_T=None,                                  # 初始噪声
    unconditional_guidance_scale=1.0,          # CFG scale
    unconditional_conditioning=None,
    jump_length=10,                            # RePaint 跳跃长度
    jump_n_sample=10,                          # RePaint 重采样次数
    n_sample=1,                                # 基本重采样
    start_resampling=100000000,                # 开始重采样阈值
    **kwargs
) -> Tuple[torch.Tensor, dict]:
    """使用 RePaint 重采样机制的采样方法"""
    ...
```

### `repaint_sampling()`

底层采样方法，提供更多控制选项。

### `get_schedule_jump()`

生成 RePaint 风格的跳跃式时间步序列。

```python
def get_schedule_jump(
    self,
    t_T: int,                    # 最大时间步
    n_sample: int,               # 重采样次数
    jump_length: int,            # 跳跃长度
    jump_n_sample: int,          # 跳跃重采样次数
    start_resampling: int        # 开始重采样阈值
) -> List[int]:
    """生成跳跃式时间步序列"""
    ...
```

## 🐛 常见问题

### Q: 为什么 RePaint 这么慢？

A: RePaint 通过多次重采样来优化边界，实际采样步数是标准方法的 5-10 倍。这是用时间换质量的权衡。

### Q: 可以加速吗？

A: 可以通过以下方式加速：
1. 减少 `S` (总时间步)
2. 增大 `jump_length` (减少跳跃频率)
3. 减少 `jump_n_sample` (减少重复次数)
4. 设置 `start_resampling` 只在后期重采样

### Q: 掩码格式是什么？

A: 
- **RePaint 格式**: `1` = 保留区域，`0` = 修复区域
- **常见格式**: `0` = 保留区域，`1` = 修复区域

如果你的掩码是常见格式，需要反转：`mask = 1 - mask`

### Q: 与原始 RePaint 的区别？

A: 主要区别：
1. 我们集成了 ControlNet 的条件控制
2. 使用 ControlNet 的潜在空间编码
3. 支持 classifier-free guidance
4. 可以与 ControlNet 的其他功能结合

### Q: 性能优化建议？

A: 
```python
# 快速预览
samples = sampler.sample(S=20, ...)

# 如果结果需要改进，使用 RePaint
samples = sampler.sample_with_repaint(
    S=50, 
    jump_length=20, 
    jump_n_sample=5,
    ...
)
```

## 📚 参考文献

1. **RePaint**: [Inpainting using Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2201.09865)
2. **ControlNet**: [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543)

## 🔗 相关链接

- [RePaint GitHub](https://github.com/andreas128/RePaint)
- [ControlNet GitHub](https://github.com/lllyasviel/ControlNet)

## 📝 更新日志

- **2025-11-15**: 初始版本，实现基本的 RePaint 重采样机制

