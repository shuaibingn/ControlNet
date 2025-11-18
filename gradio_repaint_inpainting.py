"""
ControlNet with RePaint Resampling for Image Inpainting
使用 RePaint 重采样机制进行高质量图像修复

这个脚本展示了如何使用 ControlNet + RePaint 重采样来实现更好的图像修复效果
"""

from share import *
import config

import cv2
import einops
import gradio as gr
import numpy as np
import torch
import random

from pytorch_lightning import seed_everything
from annotator.util import resize_image, HWC3
from cldm.model import create_model, load_state_dict
from cldm.ddim_hacked import DDIMSampler


# 加载模型
model = create_model('./models/cldm_v15.yaml').cpu()
model.load_state_dict(load_state_dict('./models/control_sd15_canny.pth', location='cuda'))
model = model.cuda()
ddim_sampler = DDIMSampler(model)


def process(input_image, mask_image, prompt, a_prompt, n_prompt, num_samples, image_resolution, 
            ddim_steps, guess_mode, strength, scale, seed, eta,
            use_repaint, jump_length, jump_n_sample):
    """
    处理图像修复任务
    
    Args:
        input_image: 输入图像
        mask_image: 掩码图像 (黑色=需要修复，白色=保留)
        prompt: 文本提示词
        a_prompt: 附加提示词
        n_prompt: 负面提示词
        num_samples: 生成样本数
        image_resolution: 图像分辨率
        ddim_steps: 采样步数
        use_repaint: 是否使用 RePaint 重采样
        jump_length: RePaint 跳跃长度
        jump_n_sample: RePaint 重采样次数
    """
    with torch.no_grad():
        # 处理输入图像
        img = resize_image(HWC3(input_image), image_resolution)
        H, W, C = img.shape

        # 处理掩码
        # 注意：RePaint 使用 1=保留，0=修复，与常见的掩码相反
        if mask_image is None:
            # 如果没有掩码，创建一个中心修复区域作为演示
            mask = np.ones((H, W), dtype=np.float32)
            mask[H//4:3*H//4, W//4:3*W//4] = 0
        else:
            mask = resize_image(HWC3(mask_image), image_resolution)[:, :, 0]
            mask = mask.astype(np.float32) / 255.0
            # 反转掩码：黑色(0)=修复，白色(1)=保留
        
        # 边缘检测（作为条件）
        detected_map = cv2.Canny(img, 100, 200)
        detected_map = HWC3(detected_map)

        # 归一化
        control = torch.from_numpy(detected_map.copy()).float().cuda() / 255.0
        control = torch.stack([control for _ in range(num_samples)], dim=0)
        control = einops.rearrange(control, 'b h w c -> b c h w').clone()

        # 处理原始图像
        x0 = torch.from_numpy(img.copy()).float().cuda() / 127.5 - 1.0
        x0 = torch.stack([x0 for _ in range(num_samples)], dim=0)
        x0 = einops.rearrange(x0, 'b h w c -> b c h w').clone()

        # 处理掩码
        mask_tensor = torch.from_numpy(mask.copy()).float().cuda()
        mask_tensor = torch.stack([mask_tensor for _ in range(num_samples)], dim=0)
        mask_tensor = einops.rearrange(mask_tensor, 'b h w -> b 1 h w')  # (B, 1, H, W)

        # 设置随机种子
        if seed == -1:
            seed = random.randint(0, 65535)
        seed_everything(seed)

        if config.save_memory:
            model.low_vram_shift(is_diffusing=False)

        # 准备条件
        cond = {"c_concat": [control], "c_crossattn": [model.get_learned_conditioning([prompt + ', ' + a_prompt] * num_samples)]}
        un_cond = {"c_concat": None if guess_mode else [control], "c_crossattn": [model.get_learned_conditioning([n_prompt] * num_samples)]}
        shape = (4, H // 8, W // 8)

        if config.save_memory:
            model.low_vram_shift(is_diffusing=True)

        # 设置 ControlNet 控制强度
        model.control_scales = [strength * (0.825 ** float(12 - i)) for i in range(13)] if guess_mode else ([strength] * 13)
        
        # 在潜在空间编码
        x0_latent = model.get_first_stage_encoding(model.encode_first_stage(x0))
        mask_latent = torch.nn.functional.interpolate(mask_tensor, size=(H // 8, W // 8), mode='nearest')
        # 扩展到与 latent 相同的通道数（通常是 4）
        mask_latent = mask_latent.repeat(1, x0_latent.shape[1], 1, 1)

        # 选择采样方法
        if use_repaint:
            print(f"\n{'='*60}")
            print(f"使用 RePaint 重采样机制")
            print(f"跳跃长度: {jump_length}, 重采样次数: {jump_n_sample}")
            print(f"预计总步数: ~{ddim_steps + ddim_steps // jump_length * jump_n_sample * jump_length}")
            print(f"{'='*60}\n")
            
            samples, intermediates = ddim_sampler.sample_with_repaint(
                S=ddim_steps,
                batch_size=num_samples,
                shape=shape,
                conditioning=cond["c_crossattn"][0],
                mask=mask_latent,
                x0=x0_latent,
                verbose=False,
                unconditional_guidance_scale=scale,
                unconditional_conditioning=un_cond["c_crossattn"][0],
                eta=eta,
                jump_length=jump_length,
                jump_n_sample=jump_n_sample,
            )
        else:
            print(f"\n{'='*60}")
            print(f"使用标准 DDIM 采样")
            print(f"总步数: {ddim_steps}")
            print(f"{'='*60}\n")
            
            samples, intermediates = ddim_sampler.sample(
                S=ddim_steps,
                batch_size=num_samples,
                shape=shape,
                conditioning=cond["c_crossattn"][0],
                mask=mask_latent,
                x0=x0_latent,
                verbose=False,
                unconditional_guidance_scale=scale,
                unconditional_conditioning=un_cond["c_crossattn"][0],
                eta=eta,
            )

        if config.save_memory:
            model.low_vram_shift(is_diffusing=False)

        # 解码
        x_samples = model.decode_first_stage(samples)
        x_samples = (einops.rearrange(x_samples, 'b c h w -> b h w c') * 127.5 + 127.5).cpu().numpy().clip(0, 255).astype(np.uint8)

        results = [x_samples[i] for i in range(num_samples)]
        
        # 同时返回掩码可视化
        mask_vis = (mask * 255).astype(np.uint8)
        mask_vis = cv2.cvtColor(mask_vis, cv2.COLOR_GRAY2RGB)
        mask_vis[:, :, 0] = 0  # 移除红色通道
        mask_vis[:, :, 2] = 0  # 移除蓝色通道
        
        return results + [detected_map, mask_vis]


# 创建 Gradio 界面
block = gr.Blocks().queue()
with block:
    with gr.Row():
        gr.Markdown("## ControlNet 图像修复 with RePaint 重采样\n"
                   "支持 RePaint 论文中的重采样机制，提供更好的修复质量")
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(source='upload', type="numpy", label="输入图像")
            mask_image = gr.Image(source='upload', type="numpy", label="掩码图像 (可选: 黑色=修复区域, 白色=保留区域)")
            prompt = gr.Textbox(label="提示词", value="a beautiful scene")
            run_button = gr.Button(label="运行")
            
            with gr.Accordion("高级选项", open=False):
                num_samples = gr.Slider(label="生成数量", minimum=1, maximum=4, value=1, step=1)
                image_resolution = gr.Slider(label="图像分辨率", minimum=256, maximum=768, value=512, step=64)
                strength = gr.Slider(label="Control Strength", minimum=0.0, maximum=2.0, value=1.0, step=0.01)
                guess_mode = gr.Checkbox(label='Guess Mode', value=False)
                ddim_steps = gr.Slider(label="采样步数", minimum=1, maximum=100, value=20, step=1)
                scale = gr.Slider(label="引导强度 (CFG Scale)", minimum=0.1, maximum=30.0, value=9.0, step=0.1)
                seed = gr.Slider(label="随机种子", minimum=-1, maximum=2147483647, step=1, randomize=True)
                eta = gr.Number(label="eta (DDIM)", value=0.0)
                a_prompt = gr.Textbox(label="附加提示词", value='best quality, extremely detailed')
                n_prompt = gr.Textbox(label="负面提示词", value='longbody, lowres, bad anatomy, bad hands, missing fingers, extra digit, fewer digits, cropped, worst quality, low quality')
            
            with gr.Accordion("RePaint 重采样选项", open=True):
                use_repaint = gr.Checkbox(label='启用 RePaint 重采样', value=False)
                gr.Markdown("**注意**: RePaint 会显著增加采样时间，但能提供更好的修复边界质量")
                jump_length = gr.Slider(label="跳跃长度 (Jump Length)", minimum=1, maximum=20, value=10, step=1,
                                       info="控制跳跃的步长，越大重采样越稀疏")
                jump_n_sample = gr.Slider(label="跳跃重采样次数 (Jump N Sample)", minimum=1, maximum=20, value=10, step=1,
                                         info="每个跳跃点重复的次数，越大质量越好但速度越慢")
                gr.Markdown("""
                **参数说明**:
                - **跳跃长度**: 每隔多少步进行一次跳跃重采样
                - **重采样次数**: 每次跳跃时重复采样的次数
                - **预计步数**: 约 ddim_steps + (ddim_steps/jump_length) * jump_n_sample * jump_length
                - **推荐设置**: jump_length=10, jump_n_sample=10 (RePaint 论文默认)
                - **快速设置**: jump_length=20, jump_n_sample=5
                """)
        
        with gr.Column():
            result_gallery = gr.Gallery(label='输出', show_label=False, elem_id="gallery").style(grid=2, height='auto')
    
    with gr.Row():
        gr.Examples(
            examples=[
                ["./test_imgs/dog.png", None, "a cute dog in the park", "best quality", 
                 "low quality", 1, 512, 20, False, 1.0, 9.0, 12345, 0.0, False, 10, 10],
                ["./test_imgs/room.png", None, "a modern living room", "best quality, detailed", 
                 "low quality", 1, 512, 20, False, 1.0, 9.0, 12345, 0.0, True, 10, 10],
            ],
            inputs=[input_image, mask_image, prompt, a_prompt, n_prompt, num_samples, 
                   image_resolution, ddim_steps, guess_mode, strength, scale, seed, eta,
                   use_repaint, jump_length, jump_n_sample],
            outputs=[result_gallery],
            fn=process,
        )
    
    ips = [input_image, mask_image, prompt, a_prompt, n_prompt, num_samples, image_resolution, 
           ddim_steps, guess_mode, strength, scale, seed, eta, use_repaint, jump_length, jump_n_sample]
    run_button.click(fn=process, inputs=ips, outputs=[result_gallery])


block.launch(server_name='0.0.0.0')

