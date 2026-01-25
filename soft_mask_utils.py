"""
Soft Mask 工具函数和采样器包装类

功能：
1. 边界感知的 soft mask（使用 distance transform）
2. 边界重采样支持（RePaint-style boundary revisiting）

这个文件独立于 ddim_hacked.py，不需要修改原始代码。
"""

import torch
import numpy as np
import cv2
from scipy import ndimage
from tqdm import tqdm


# ==================== Soft Mask 工具函数 ====================

def create_soft_mask_from_binary(binary_mask, sigma=30.0, method='linear'):
    """
    从二值 mask 创建边界感知的 soft mask

    原理：使用 distance transform 计算每个像素到边界的距离，
    然后用距离来创建平滑的权重过渡。

    公式：w = clip(distance_to_boundary / sigma, 0, 1)

    Args:
        binary_mask: numpy array (H, W) 或 torch tensor，1=保留，0=修复
        sigma: 过渡宽度参数（越大过渡越平滑）
        method: 'gaussian' 或 'linear'，衰减方法

    Returns:
        soft_mask: 与输入同类型，0~1 的连续值 mask
    """
    is_tensor = isinstance(binary_mask, torch.Tensor)
    device = binary_mask.device if is_tensor else None

    if is_tensor:
        # 处理 tensor: (B, C, H, W) 或 (H, W)
        if binary_mask.dim() == 4:
            # batch 处理
            batch_results = []
            for b in range(binary_mask.shape[0]):
                # 只取第一个通道
                mask_np = binary_mask[b, 0].cpu().numpy()
                soft_np = _compute_soft_mask(mask_np, sigma, method)
                batch_results.append(soft_np)
            soft_np = np.stack(batch_results, axis=0)
            # 扩展回 (B, C, H, W)
            soft_np = np.expand_dims(soft_np, axis=1)
            soft_np = np.repeat(soft_np, binary_mask.shape[1], axis=1)
            return torch.from_numpy(soft_np).float().to(device)
        else:
            mask_np = binary_mask.cpu().numpy()
            soft_np = _compute_soft_mask(mask_np, sigma, method)
            return torch.from_numpy(soft_np).float().to(device)
    else:
        return _compute_soft_mask(binary_mask, sigma, method)


def _compute_soft_mask(mask_np, sigma, method):
    """
    计算单个 mask 的 soft 版本

    Args:
        mask_np: numpy array (H, W)，1=保留，0=修复
        sigma: 衰减参数
        method: 衰减方法

    Returns:
        soft_mask: numpy array (H, W)，0~1 连续值
    """
    # 确保是二值 mask
    binary = (mask_np > 0.5).astype(np.uint8)

    # 对于保留区域（1），计算到修复区域（0）的距离
    # 这样边界处距离为0，深入保留区域距离逐渐增加
    dist_from_unknown = ndimage.distance_transform_edt(binary)

    if method == 'gaussian':
        # 高斯衰减: w(x,y) = 1 - exp(-d(x,y)² / σ²)
        # 边界处 d=0，w=0；远离边界 d->∞，w->1
        soft_mask = 1.0 - np.exp(-(dist_from_unknown ** 2) / (sigma ** 2))
    elif method == 'linear':
        # 线性衰减: w = clip(d / sigma, 0, 1)
        soft_mask = np.clip(dist_from_unknown / sigma, 0, 1)
    else:
        raise ValueError(f"Unknown method: {method}")

    return soft_mask.astype(np.float32)


def create_boundary_mask(binary_mask, boundary_width=20):
    """
    创建边界区域 mask，用于标识哪些区域需要更多重采样

    Args:
        binary_mask: numpy array 或 torch tensor，1=保留，0=修复
        boundary_width: 边界宽度（像素）

    Returns:
        boundary_mask: 边界区域为1，其他为0
    """
    is_tensor = isinstance(binary_mask, torch.Tensor)
    device = binary_mask.device if is_tensor else None

    if is_tensor:
        if binary_mask.dim() == 4:
            mask_np = binary_mask[0, 0].cpu().numpy()
        else:
            mask_np = binary_mask.cpu().numpy()
    else:
        mask_np = binary_mask

    binary = (mask_np > 0.5).astype(np.uint8)

    # 膨胀保留区域
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (boundary_width, boundary_width))
    dilated = cv2.dilate(binary, kernel, iterations=1)

    # 腐蚀保留区域
    eroded = cv2.erode(binary, kernel, iterations=1)

    # 边界 = 膨胀 - 腐蚀
    boundary = dilated - eroded
    boundary = (boundary > 0).astype(np.float32)

    if is_tensor:
        if binary_mask.dim() == 4:
            boundary = np.expand_dims(boundary, axis=(0, 1))
            boundary = np.repeat(boundary, binary_mask.shape[1], axis=1)
        return torch.from_numpy(boundary).float().to(device)

    return boundary


# ==================== Soft Mask 采样器 ====================

class SoftMaskSampler:
    """
    支持 Soft Mask 的采样器包装类

    这个类包装了原始的 DDIMSampler，添加了：
    1. 边界感知的 soft mask 混合
    2. 边界区域的重采样支持

    使用方法：
        soft_sampler = SoftMaskSampler(ddim_sampler)
        samples, _ = soft_sampler.sample(
            S=steps,
            conditioning=cond,
            mask=mask_latent,
            x0=x0_latent,
            soft_mask_sigma=30.0,
            boundary_revisit=True,
            ...
        )
    """

    def __init__(self, ddim_sampler):
        """
        Args:
            ddim_sampler: 原始的 DDIMSampler 实例
        """
        self.sampler = ddim_sampler
        self.model = ddim_sampler.model

    @torch.no_grad()
    def sample(self,
               S,
               batch_size,
               shape,
               conditioning=None,
               callback=None,
               img_callback=None,
               quantize_x0=False,
               eta=0.,
               mask=None,
               x0=None,
               temperature=1.,
               noise_dropout=0.,
               score_corrector=None,
               corrector_kwargs=None,
               verbose=True,
               x_T=None,
               log_every_t=100,
               unconditional_guidance_scale=1.,
               unconditional_conditioning=None,
               dynamic_threshold=None,
               ucg_schedule=None,
               # Soft mask parameters
               use_soft_mask=True,
               soft_mask_sigma=30.0,
               # Boundary revisiting parameters
               boundary_revisit=False,
               boundary_width=20,
               boundary_extra_steps=5,
               boundary_jump_interval=10,
               **kwargs):
        """
        使用 Soft Mask 的采样方法

        新增参数：
            use_soft_mask: 是否启用 soft mask
            soft_mask_sigma: soft mask 过渡宽度
            boundary_revisit: 是否启用边界重采样
            boundary_width: 边界区域宽度
            boundary_extra_steps: 边界额外重采样次数
            boundary_jump_interval: 重采样间隔
        """
        # 先调用原始的 make_schedule
        self.sampler.make_schedule(ddim_num_steps=S, ddim_eta=eta, verbose=verbose)

        device = self.model.betas.device
        C, H, W = shape
        size = (batch_size, C, H, W)

        print(f'Data shape for Soft Mask DDIM sampling is {size}, eta {eta}')
        print(f'Soft mask: sigma={soft_mask_sigma}, enabled={use_soft_mask}')
        print(f'Boundary revisit: enabled={boundary_revisit}, width={boundary_width}, extra_steps={boundary_extra_steps}')

        # 初始化
        if x_T is None:
            img = torch.randn(size, device=device)
        else:
            img = x_T

        timesteps = self.sampler.ddim_timesteps

        # 预计算 soft mask
        soft_mask = None
        boundary_mask_latent = None

        if mask is not None and use_soft_mask:
            print(f"  创建 soft mask (sigma={soft_mask_sigma})...")
            soft_mask = create_soft_mask_from_binary(mask, sigma=soft_mask_sigma, method='linear')
            print(f"  Soft mask 范围: [{soft_mask.min().item():.3f}, {soft_mask.max().item():.3f}]")

            if boundary_revisit:
                print(f"  创建边界 mask (width={boundary_width})...")
                boundary_mask = create_boundary_mask(mask, boundary_width=boundary_width)
                boundary_mask_latent = boundary_mask if boundary_mask.dim() == 4 else boundary_mask.unsqueeze(0).unsqueeze(0)
                if boundary_mask_latent.shape[0] != batch_size:
                    boundary_mask_latent = boundary_mask_latent.repeat(batch_size, 1, 1, 1)

        intermediates = {'x_inter': [img], 'pred_x0': [img]}
        time_range = np.flip(timesteps)
        total_steps = timesteps.shape[0]

        print(f"Running Soft Mask DDIM Sampling with {total_steps} timesteps")

        iterator = tqdm(time_range, desc='Soft Mask DDIM Sampler', total=total_steps)

        for i, step in enumerate(iterator):
            index = total_steps - i - 1
            ts = torch.full((batch_size,), step, device=device, dtype=torch.long)

            # 使用 soft mask 进行混合
            if mask is not None:
                assert x0 is not None
                img_orig = self.model.q_sample(x0, ts)

                if use_soft_mask and soft_mask is not None:
                    # Soft mask 混合: w * x_known + (1 - w) * x_gen
                    img = soft_mask * img_orig + (1. - soft_mask) * img
                else:
                    # 原始硬切换
                    img = img_orig * mask + (1. - mask) * img

            if ucg_schedule is not None:
                unconditional_guidance_scale = ucg_schedule[i]

            # 调用原始的 p_sample_ddim
            outs = self.sampler.p_sample_ddim(
                img, conditioning, ts, index=index,
                use_original_steps=False,
                quantize_denoised=quantize_x0,
                temperature=temperature,
                noise_dropout=noise_dropout,
                score_corrector=score_corrector,
                corrector_kwargs=corrector_kwargs,
                unconditional_guidance_scale=unconditional_guidance_scale,
                unconditional_conditioning=unconditional_conditioning,
                dynamic_threshold=dynamic_threshold
            )
            img, pred_x0 = outs

            # 边界重采样（RePaint-style boundary revisiting）
            if boundary_revisit and boundary_mask_latent is not None and i > 0:
                if i % boundary_jump_interval == 0 and index > boundary_extra_steps:
                    for revisit_step in range(boundary_extra_steps):
                        # 计算回退的时间步
                        revisit_idx = min(i + revisit_step + 1, total_steps - 1)
                        revisit_t = int(time_range[revisit_idx]) if revisit_idx < len(time_range) else int(time_range[-1])
                        revisit_ts = torch.full((batch_size,), revisit_t, device=device, dtype=torch.long)

                        # 在边界区域添加噪声
                        img_noised = self.model.q_sample(img, revisit_ts)
                        img = boundary_mask_latent * img_noised + (1. - boundary_mask_latent) * img

                        # 重新融合原图
                        if mask is not None:
                            img_orig_revisit = self.model.q_sample(x0, revisit_ts)
                            if use_soft_mask and soft_mask is not None:
                                img = soft_mask * img_orig_revisit + (1. - soft_mask) * img
                            else:
                                img = img_orig_revisit * mask + (1. - mask) * img

                        # 重新去噪
                        revisit_index = total_steps - revisit_idx - 1
                        if revisit_index >= 0:
                            outs = self.sampler.p_sample_ddim(
                                img, conditioning, revisit_ts, index=revisit_index,
                                use_original_steps=False,
                                quantize_denoised=quantize_x0,
                                temperature=temperature,
                                noise_dropout=noise_dropout,
                                unconditional_guidance_scale=unconditional_guidance_scale,
                                unconditional_conditioning=unconditional_conditioning,
                                dynamic_threshold=dynamic_threshold
                            )
                            img, _ = outs

            if callback:
                callback(i)
            if img_callback:
                img_callback(pred_x0, i)

            if index % log_every_t == 0 or index == total_steps - 1:
                intermediates['x_inter'].append(img)
                intermediates['pred_x0'].append(pred_x0)

        return img, intermediates


# ==================== 空间变化去噪采样器 ====================

class SpatialVaryingStrengthSampler:
    """
    空间变化强度采样器（正确实现）

    核心思想：过渡区的每个像素有一个 strength ∈ [0, 1]
    - strength = 0：保留区，不参与扩散（保持原图）
    - strength = 1：生成区，完全参与扩散（正常生成）
    - strength = 0.5：过渡区，部分参与扩散

    加噪和去噪使用【相同的 strength_mask】，对称处理：
    - 加噪：x_t = x0 + strength * (x_t_full - x0)
    - 去噪：x_{t-1} = x0 + strength * (x_{t-1}_full - x0)

    这样就像扩散模型的时间步：
    - strength=0 相当于 t=0（不加噪不去噪）
    - strength=1 相当于 t=T（完全加噪完全去噪）
    - strength=0.5 相当于 t=T/2（一半强度）
    """

    def __init__(self, ddim_sampler):
        self.sampler = ddim_sampler
        self.model = ddim_sampler.model

    def _create_strength_mask(self, binary_mask, sigma):
        """
        创建强度 mask（过渡区横跨边界，一半在内一半在外）

        Args:
            binary_mask: 1=保留，0=生成
            sigma: 过渡宽度（总宽度，一半在生成区内，一半在保留区内）

        Returns:
            strength_mask: 0=保留原图，1=完全生成

        过渡区示意图:
            保留区        |  边界  |        生成区
            ─────────────|───────|─────────────
            强度=0       | 0→0.5 | 0.5→1      强度=1
                 ←sigma/2→|      |←sigma/2→
        """
        is_tensor = isinstance(binary_mask, torch.Tensor)
        device = binary_mask.device if is_tensor else None

        if is_tensor:
            if binary_mask.dim() == 4:
                mask_np = binary_mask[0, 0].cpu().numpy()
            else:
                mask_np = binary_mask.cpu().numpy()
        else:
            mask_np = binary_mask

        # 确保是二值 mask：1=保留，0=生成
        binary = (mask_np > 0.5).astype(np.uint8)
        gen_region = 1 - binary  # 1=生成区，0=保留区

        half_sigma = sigma / 2.0

        # 计算生成区内每个像素到边界的距离（向内）
        dist_inside_gen = ndimage.distance_transform_edt(gen_region)

        # 计算保留区内每个像素到边界的距离（向外）
        dist_inside_preserve = ndimage.distance_transform_edt(binary)

        # 创建强度 mask
        strength_mask = np.zeros_like(mask_np, dtype=np.float32)

        # 生成区内部（距离边界 > half_sigma）：强度 = 1.0
        strength_mask[dist_inside_gen > half_sigma] = 1.0

        # 生成区边界附近（0 < 距离 <= half_sigma）：强度从 0.5 到 1.0
        gen_transition = (dist_inside_gen > 0) & (dist_inside_gen <= half_sigma)
        if half_sigma > 0:
            # 距离越大，强度越高：0.5 + 0.5 * (dist / half_sigma)
            strength_mask[gen_transition] = 0.5 + 0.5 * (dist_inside_gen[gen_transition] / half_sigma)

        # 保留区边界附近（0 < 距离 <= half_sigma）：强度从 0.5 到 0.0
        preserve_transition = (dist_inside_preserve > 0) & (dist_inside_preserve <= half_sigma)
        if half_sigma > 0:
            # 距离越大，强度越低：0.5 * (1 - dist / half_sigma)
            strength_mask[preserve_transition] = 0.5 * (1.0 - dist_inside_preserve[preserve_transition] / half_sigma)

        # 保留区内部（距离边界 > half_sigma）：强度 = 0.0（已经是0）

        # 转换回 tensor
        if is_tensor:
            if binary_mask.dim() == 4:
                strength_mask = np.expand_dims(strength_mask, axis=(0, 1))
                strength_mask = np.repeat(strength_mask, binary_mask.shape[0], axis=0)
                strength_mask = np.repeat(strength_mask, binary_mask.shape[1], axis=1)
            return torch.from_numpy(strength_mask).float().to(device)
        else:
            return strength_mask

    @torch.no_grad()
    def sample(self,
               S,
               batch_size,
               shape,
               conditioning=None,
               callback=None,
               img_callback=None,
               quantize_x0=False,
               eta=0.,
               mask=None,
               x0=None,
               temperature=1.,
               noise_dropout=0.,
               score_corrector=None,
               corrector_kwargs=None,
               verbose=True,
               x_T=None,
               log_every_t=100,
               unconditional_guidance_scale=1.,
               unconditional_conditioning=None,
               dynamic_threshold=None,
               ucg_schedule=None,
               # 空间变化强度参数
               use_spatial_varying=True,
               strength_sigma=30.0,
               **kwargs):
        """
        空间变化强度采样

        Args:
            use_spatial_varying: 是否启用空间变化强度
            strength_sigma: 过渡带宽度
        """
        self.sampler.make_schedule(ddim_num_steps=S, ddim_eta=eta, verbose=verbose)

        device = self.model.betas.device
        C, H, W = shape
        size = (batch_size, C, H, W)

        print(f'Data shape: {size}, eta {eta}')
        print(f'Spatial varying strength: enabled={use_spatial_varying}, sigma={strength_sigma}')

        # 初始化
        if x_T is None:
            img = torch.randn(size, device=device)
        else:
            img = x_T

        timesteps = self.sampler.ddim_timesteps

        # 创建统一的 strength_mask（加噪和去噪共用）
        strength_mask = None
        if mask is not None and use_spatial_varying:
            print(f"  创建 strength mask (sigma={strength_sigma})...")
            strength_mask = self._create_strength_mask(mask, sigma=strength_sigma)
            print(f"  Strength mask 范围: [{strength_mask.min().item():.3f}, {strength_mask.max().item():.3f}]")
            print(f"  - 0 = 保留原图，1 = 完全生成")

        intermediates = {'x_inter': [img], 'pred_x0': [img]}
        time_range = np.flip(timesteps)
        total_steps = timesteps.shape[0]

        print(f"Running Spatial Varying Strength Sampling with {total_steps} timesteps")
        print(f"  方案A: 基于距离的噪声强度调制 (Noise Modulation)")

        iterator = tqdm(time_range, desc='Spatial Varying Strength Sampler', total=total_steps)

        for i, step in enumerate(iterator):
            index = total_steps - i - 1
            ts = torch.full((batch_size,), step, device=device, dtype=torch.long)

            # ============================================================
            # 方案A: 基于距离的噪声强度调制 (数学正确版本)
            # ============================================================
            #
            # 核心思想：距离 D 调制噪声强度，而不是直接混合图像
            #
            # 标准前向扩散: x_t = √ᾱ_t · x0 + √(1-ᾱ_t) · ε
            # 调制后:       x_t = √ᾱ_t · x0 + D · √(1-ᾱ_t) · ε
            #             = x0 + D · (x_t_full - x0)
            #
            # 关键：去噪后混合的变量必须在【同一时间步 t-1】
            # ============================================================

            # ============ 1. 加噪阶段：噪声强度调制 ============
            if mask is not None and x0 is not None:
                # 原图在当前时间步 t 的标准加噪版本
                x0_noised_t = self.model.q_sample(x0, ts)

                if strength_mask is not None:
                    # 【噪声调制】x0_at_t = x0 + D · (x0_noised_t - x0)
                    # D=0 (保留区): x0_at_t = x0 (无噪声，保持原图)
                    # D=1 (生成区): x0_at_t = x0_noised_t (正常噪声)
                    # D=0.5 (边界): x0_at_t = 0.5*x0 + 0.5*x0_noised_t (一半噪声)
                    x0_at_t = x0 + strength_mask * (x0_noised_t - x0)

                    # 混合：保留区用调制后的 x0_at_t，生成区保持当前 img
                    img = (1. - strength_mask) * x0_at_t + strength_mask * img
                else:
                    # 硬边界（无调制）
                    img = mask * x0_noised_t + (1. - mask) * img

            if ucg_schedule is not None:
                unconditional_guidance_scale = ucg_schedule[i]

            # ============ 2. 去噪：标准 DDIM 步骤 ============
            outs = self.sampler.p_sample_ddim(
                img, conditioning, ts, index=index,
                use_original_steps=False,
                quantize_denoised=quantize_x0,
                temperature=temperature,
                noise_dropout=noise_dropout,
                score_corrector=score_corrector,
                corrector_kwargs=corrector_kwargs,
                unconditional_guidance_scale=unconditional_guidance_scale,
                unconditional_conditioning=unconditional_conditioning,
                dynamic_threshold=dynamic_threshold
            )
            img_denoised, pred_x0 = outs

            # ============ 3. 去噪后混合：同一时间步 t-1 的变量 ============
            # 【关键修正】不能混合 x0 (t=0) 和 img_denoised (t-1)
            # 必须混合同一时间步的变量！
            if strength_mask is not None and x0 is not None:
                # 计算 t-1 时间步
                if i < total_steps - 1:
                    # 还有下一步，计算 x0 在 t-1 的调制版本
                    ts_prev = torch.full((batch_size,), time_range[i + 1], device=device, dtype=torch.long)
                    x0_noised_t_prev = self.model.q_sample(x0, ts_prev)
                    # 噪声调制
                    x0_at_t_prev = x0 + strength_mask * (x0_noised_t_prev - x0)
                else:
                    # 最后一步，t-1 = 0，直接用 x0
                    x0_at_t_prev = x0

                # 【同一时间步 t-1 的变量混合】
                # D=0 (保留区): img = x0_at_t_prev (接近 x0)
                # D=1 (生成区): img = img_denoised (正常去噪结果)
                img = (1. - strength_mask) * x0_at_t_prev + strength_mask * img_denoised
            else:
                img = img_denoised

            if callback:
                callback(i)
            if img_callback:
                img_callback(pred_x0, i)

            if index % log_every_t == 0 or index == total_steps - 1:
                intermediates['x_inter'].append(img)
                intermediates['pred_x0'].append(pred_x0)

        return img, intermediates


# 保留旧的类名作为别名，兼容现有代码
SpatialVaryingDenoiseSampler = SpatialVaryingStrengthSampler
