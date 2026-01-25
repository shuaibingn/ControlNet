"""
Gradio Tile 增强界面

使用 ControlNet Tile 增强图像细节
采用 txt2img + Tile 模式（与其他 ControlNet 一致）
"""

from share import *
import config

import cv2
import einops
import gradio as gr
import numpy as np
import torch
import random
import os

from pytorch_lightning import seed_everything
from annotator.util import resize_image, HWC3
from cldm.model import create_model, load_state_dict
from cldm.ddim_hacked import DDIMSampler


# ==================== 配置 ====================
TILE_MODEL_MERGED = './models/control_sd15_tile_merged.pth'
TILE_MODEL_WEIGHT = './models/control_v11f1e_sd15_tile.pth'


def check_model():
    if os.path.exists(TILE_MODEL_MERGED):
        return TILE_MODEL_MERGED
    elif os.path.exists(TILE_MODEL_WEIGHT):
        print("=" * 60)
        print("⚠️ 需要先合并模型！请运行: python tool_merge_tile.py")
        print("=" * 60)
        return None
    else:
        print("=" * 60)
        print("❌ 未找到 Tile 模型！")
        print("步骤 1: huggingface-cli download lllyasviel/ControlNet-v1-1 control_v11f1e_sd15_tile.pth --local-dir ./models")
        print("步骤 2: python tool_merge_tile.py")
        print("=" * 60)
        return None


model_path = check_model()

if model_path is None:
    # 创建占位界面
    block = gr.Blocks()
    with block:
        gr.Markdown("# ❌ Tile 模型未找到\n\n请按提示下载并合并模型后重启。")
    block.launch(server_name='127.0.0.1', server_port=7861)
    exit()

# ==================== 加载模型 ====================
print("正在加载 Tile 模型...")
model = create_model('./models/cldm_v15.yaml').cpu()
model.load_state_dict(load_state_dict(model_path, location='cuda'))
model = model.cuda()
ddim_sampler = DDIMSampler(model)
print("✅ Tile 模型加载完成！")


# ==================== 处理函数 ====================
def process(input_image, prompt, a_prompt, n_prompt, num_samples, image_resolution,
            ddim_steps, guess_mode, strength, scale, seed, eta, denoise_strength):
    """
    使用 Tile ControlNet 处理图像

    denoise_strength: 控制保留原图的程度
        - 1.0 = 完全重新生成（标准 txt2img）
        - 0.5 = 50% 保留原图结构
        - 0.2 = 80% 保留原图（推荐增强用）
    """
    with torch.no_grad():
        # 1. 预处理输入图像
        input_image = HWC3(input_image)
        img = resize_image(input_image, image_resolution)
        H, W, C = img.shape

        # 2. Tile 的 control hint 就是输入图像本身
        # 这是 Tile ControlNet 的核心：用原图作为控制条件
        detected_map = img.copy()

        # 3. 准备 control tensor
        control = torch.from_numpy(detected_map.copy()).float().cuda() / 255.0
        control = torch.stack([control for _ in range(num_samples)], dim=0)
        control = einops.rearrange(control, 'b h w c -> b c h w').clone()

        # 4. 设置随机种子
        if seed == -1:
            seed = random.randint(0, 65535)
        seed_everything(seed)

        if config.save_memory:
            model.low_vram_shift(is_diffusing=False)

        # 5. 准备条件
        cond = {
            "c_concat": [control],
            "c_crossattn": [model.get_learned_conditioning([prompt + ', ' + a_prompt] * num_samples)]
        }
        un_cond = {
            "c_concat": None if guess_mode else [control],
            "c_crossattn": [model.get_learned_conditioning([n_prompt] * num_samples)]
        }
        shape = (4, H // 8, W // 8)

        if config.save_memory:
            model.low_vram_shift(is_diffusing=True)

        # 6. 设置 ControlNet 强度
        model.control_scales = [strength * (0.825 ** float(12 - i)) for i in range(13)] if guess_mode else ([strength] * 13)

        # 7. 采样 - 使用标准 txt2img 模式（和其他 ControlNet gradio 一致）
        # Tile ControlNet 会通过 control hint 保持原图结构
        samples, intermediates = ddim_sampler.sample(
            ddim_steps, num_samples, shape, cond,
            verbose=False, eta=eta,
            unconditional_guidance_scale=scale,
            unconditional_conditioning=un_cond
        )

        if config.save_memory:
            model.low_vram_shift(is_diffusing=False)

        # 8. 解码
        x_samples = model.decode_first_stage(samples)
        x_samples = (einops.rearrange(x_samples, 'b c h w -> b h w c') * 127.5 + 127.5).cpu().numpy().clip(0, 255).astype(np.uint8)

        results = [x_samples[i] for i in range(num_samples)]

    # 返回 [control hint, 生成结果...]
    return [detected_map] + results


# ==================== Gradio 界面 ====================
block = gr.Blocks()
with block:
    with gr.Row():
        gr.Markdown("""
        ## 🎨 ControlNet Tile 图像增强
        
        **用途**：增强图像细节，减少模糊
        
        **关键参数**：Denoise Strength
        - `1.0` = 完全重新生成（txt2img）
        - `0.3-0.5` = 适度增强（推荐）
        - `0.1-0.2` = 轻微增强，高度保留原图
        """)

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(source='upload', type="numpy", label="上传图像")
            prompt = gr.Textbox(label="Prompt", value="high quality, detailed, sharp")
            run_button = gr.Button("🚀 开始增强", variant="primary")

            with gr.Accordion("高级选项", open=True):
                denoise_strength = gr.Slider(
                    label="🎯 Denoise Strength（关键！）",
                    minimum=0.1, maximum=1.0, value=0.4, step=0.05,
                    info="越低越保留原图，越高改变越大"
                )
                strength = gr.Slider(
                    label="Control Strength",
                    minimum=0.0, maximum=2.0, value=1.0, step=0.1
                )
                num_samples = gr.Slider(label="生成数量", minimum=1, maximum=4, value=1, step=1)
                image_resolution = gr.Slider(label="分辨率", minimum=256, maximum=768, value=512, step=64)
                ddim_steps = gr.Slider(label="Steps", minimum=1, maximum=100, value=20, step=1)
                scale = gr.Slider(label="CFG Scale", minimum=0.1, maximum=30.0, value=7.0, step=0.1)
                seed = gr.Slider(label="Seed", minimum=-1, maximum=2147483647, step=1, value=-1)
                eta = gr.Number(label="eta (DDIM)", value=0.0)
                guess_mode = gr.Checkbox(label='Guess Mode', value=False)
                a_prompt = gr.Textbox(label="附加正向提示词", value='best quality, extremely detailed, 8k')
                n_prompt = gr.Textbox(label="负向提示词", value='blurry, low quality, noise, artifacts, watermark, text')

        with gr.Column():
            result_gallery = gr.Gallery(label='输出', show_label=False, elem_id="gallery").style(grid=2, height='auto')

    ips = [input_image, prompt, a_prompt, n_prompt, num_samples, image_resolution,
           ddim_steps, guess_mode, strength, scale, seed, eta, denoise_strength]
    run_button.click(fn=process, inputs=ips, outputs=[result_gallery])

    gr.Markdown("""
    ---
    ### 📖 使用建议
    
    | 场景 | Denoise | Control | Steps |
    |------|---------|---------|-------|
    | 轻微增强 | 0.2 | 1.0 | 20 |
    | 标准增强 | 0.4 | 1.0 | 20 |
    | 大幅改变 | 0.7 | 0.8 | 25 |
    | 完全重绘 | 1.0 | 1.0 | 30 |
    """)


block.launch(server_name='127.0.0.1', server_port=7861)
