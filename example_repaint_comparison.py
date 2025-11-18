"""
对比示例：标准 DDIM vs RePaint 重采样

这个脚本展示如何在相同条件下对比两种采样方法的效果
"""

import torch
import numpy as np
from PIL import Image
import cv2
from cldm.model import create_model, load_state_dict
from cldm.ddim_hacked import DDIMSampler
from pytorch_lightning import seed_everything
import time


def load_image(path, size=512):
    """加载并预处理图像"""
    img = Image.open(path).convert('RGB')
    img = img.resize((size, size))
    img = np.array(img).astype(np.float32) / 127.5 - 1.0
    return img


def create_center_mask(size, mask_ratio=0.3):
    """创建中心修复区域的掩码"""
    mask = np.ones((size, size), dtype=np.float32)
    margin = int(size * (1 - mask_ratio) / 2)
    mask[margin:-margin, margin:-margin] = 0
    return mask


def save_result(img, path):
    """保存结果图像"""
    if isinstance(img, torch.Tensor):
        img = img.cpu().numpy()
    img = ((img + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    if img.ndim == 4:
        img = img[0]
    if img.shape[0] == 3:
        img = np.transpose(img, (1, 2, 0))
    Image.fromarray(img).save(path)
    print(f"已保存: {path}")


def main():
    """主函数：对比标准 DDIM 和 RePaint"""

    print("\n" + "="*70)
    print("ControlNet 图像修复对比: 标准 DDIM vs RePaint 重采样")
    print("="*70 + "\n")

    # ==================== 配置 ====================
    # IMAGE_PATH = "./test_imgs/000000001706.jpg"  # 修改为你的图像路径
    OUTPUT_DIR = "./comparison_results/"
    IMAGE_SIZE = 512
    PROMPT = "a cute dog in the park"
    SEED = 42

    # 采样参数
    DDIM_STEPS = 20
    REPAINT_STEPS = 50
    REPAINT_JUMP_LENGTH = 10
    REPAINT_JUMP_N_SAMPLE = 5
    CFG_SCALE = 9.0

    # ==================== 加载模型 ====================
    print("1. 加载 ControlNet 模型...")
    model = create_model('./models/cldm_v15.yaml').cpu()
    model.load_state_dict(load_state_dict('./models/control_sd15_canny.pth', location='cuda'))
    model = model.cuda()
    sampler = DDIMSampler(model)
    print("✅ 模型加载完成\n")

    # ==================== 准备数据 ====================
    print("2. 准备图像数据...")

    # 加载图像
    img = load_image(IMAGE_PATH, IMAGE_SIZE)
    print(f"  图像尺寸: {img.shape}")

    # 创建掩码
    mask = create_center_mask(IMAGE_SIZE, mask_ratio=0.4)
    print(f"  掩码尺寸: {mask.shape}")
    print(f"  修复区域比例: {(mask == 0).mean():.2%}")

    # 边缘检测作为控制条件
    img_uint8 = ((img + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    edges = cv2.Canny(img_uint8, 100, 200)
    control = np.stack([edges] * 3, axis=-1).astype(np.float32) / 255.0

    # 转换为 PyTorch 张量
    img_tensor = torch.from_numpy(img).float().cuda()
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

    mask_tensor = torch.from_numpy(mask).float().cuda()
    mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

    control_tensor = torch.from_numpy(control).float().cuda()
    control_tensor = control_tensor.permute(2, 0, 1).unsqueeze(0)

    print("✅ 数据准备完成\n")

    # ==================== 编码到潜在空间 ====================
    print("3. 编码到潜在空间...")
    with torch.no_grad():
        x0_latent = model.get_first_stage_encoding(model.encode_first_stage(img_tensor))

        # 调整 mask 到潜在空间尺寸，并匹配通道数
        mask_latent = torch.nn.functional.interpolate(
            mask_tensor,
            size=(IMAGE_SIZE // 8, IMAGE_SIZE // 8),
            mode='nearest'
        )
        # 扩展到与 latent 相同的通道数（通常是 4）
        mask_latent = mask_latent.repeat(1, x0_latent.shape[1], 1, 1)

    print(f"  潜在空间尺寸: {x0_latent.shape}")
    print(f"  掩码尺寸: {mask_latent.shape}")
    print("✅ 编码完成\n")

    # ==================== 准备条件 ====================
    print("4. 准备条件信息...")
    text_embedding = model.get_learned_conditioning([PROMPT])
    unconditional_embedding = model.get_learned_conditioning([""])

    # 设置 ControlNet 控制强度（关键！）
    CONTROL_STRENGTH = 1.0
    model.control_scales = [CONTROL_STRENGTH] * 13

    # ControlNet 需要字典格式的条件
    cond = {
        "c_concat": [control_tensor],  # 使用边缘控制
        "c_crossattn": [text_embedding]
    }
    un_cond = {
        "c_concat": [control_tensor],  # 使用边缘控制
        "c_crossattn": [unconditional_embedding]
    }
    print(f"✅ 条件准备完成 (Control Strength: {CONTROL_STRENGTH})\n")

    # ==================== 标准 DDIM 采样 ====================
    print("="*70)
    print("5. 运行标准 DDIM 采样")
    print("="*70)
    print(f"  步数: {DDIM_STEPS}")
    print(f"  CFG Scale: {CFG_SCALE}")

    seed_everything(SEED)
    start_time = time.time()

    try:
        samples_ddim, intermediates_ddim = sampler.sample(
            S=DDIM_STEPS,
            batch_size=1,
            shape=(4, IMAGE_SIZE // 8, IMAGE_SIZE // 8),
            conditioning=cond,
            mask=mask_latent,
            x0=x0_latent,
            verbose=False,
            unconditional_guidance_scale=CFG_SCALE,
            unconditional_conditioning=un_cond,
            log_every_t=5,  # 每5步保存一次中间结果
        )

        ddim_time = time.time() - start_time
        print(f"\n✅ DDIM 采样完成")
        print(f"  用时: {ddim_time:.2f} 秒")

        # 解码并保存最终结果
        result_ddim = model.decode_first_stage(samples_ddim)
        save_result(result_ddim, f"{OUTPUT_DIR}result_ddim.png")

        # 保存中间步骤
        print(f"  保存 DDIM 中间步骤...")
        if 'x_inter' in intermediates_ddim:
            for idx, x_inter in enumerate(intermediates_ddim['x_inter'][::2]):  # 每隔一个保存
                if idx < 10:  # 只保存前10个
                    inter_decoded = model.decode_first_stage(x_inter.unsqueeze(0) if x_inter.dim() == 3 else x_inter)
                    save_result(inter_decoded, f"{OUTPUT_DIR}ddim_step_{idx:03d}.png")

    except Exception as e:
        print(f"❌ DDIM 采样失败: {e}")
        import traceback
        traceback.print_exc()
        result_ddim = None

    print()

    # # ==================== RePaint 采样 ====================
    # print("="*70)
    # print("6. 运行 RePaint 重采样")
    # print("="*70)
    # print(f"  步数: {REPAINT_STEPS}")
    # print(f"  跳跃长度: {REPAINT_JUMP_LENGTH}")
    # print(f"  重采样次数: {REPAINT_JUMP_N_SAMPLE}")
    # print(f"  CFG Scale: {CFG_SCALE}")
    #
    # estimated_steps = REPAINT_STEPS + (REPAINT_STEPS // REPAINT_JUMP_LENGTH) * REPAINT_JUMP_N_SAMPLE * REPAINT_JUMP_LENGTH
    # print(f"  预计总步数: ~{estimated_steps}")
    #
    # seed_everything(SEED)
    # start_time = time.time()
    #
    # try:
    #     samples_repaint, intermediates_repaint = sampler.sample_with_repaint(
    #         S=REPAINT_STEPS,
    #         batch_size=1,
    #         shape=(4, IMAGE_SIZE // 8, IMAGE_SIZE // 8),
    #         conditioning=cond,
    #         mask=mask_latent,
    #         x0=x0_latent,
    #         verbose=False,
    #         unconditional_guidance_scale=CFG_SCALE,
    #         unconditional_conditioning=un_cond,
    #         jump_length=REPAINT_JUMP_LENGTH,
    #         jump_n_sample=REPAINT_JUMP_N_SAMPLE,
    #         log_every_t=20,  # 每20步保存一次中间结果
    #     )
    #
    #     repaint_time = time.time() - start_time
    #     print(f"\n✅ RePaint 采样完成")
    #     print(f"  用时: {repaint_time:.2f} 秒")
    #     print(f"  相比 DDIM 慢了: {repaint_time / ddim_time:.2f}x")
    #
    #     # 解码并保存最终结果
    #     result_repaint = model.decode_first_stage(samples_repaint)
    #     save_result(result_repaint, f"{OUTPUT_DIR}result_repaint.png")
    #
    #     # 保存中间步骤
    #     print(f"  保存 RePaint 中间步骤...")
    #     if 'x_inter' in intermediates_repaint:
    #         for idx, x_inter in enumerate(intermediates_repaint['x_inter'][::5]):  # 每隔5个保存
    #             if idx < 15:  # 只保存前15个
    #                 inter_decoded = model.decode_first_stage(x_inter.unsqueeze(0) if x_inter.dim() == 3 else x_inter)
    #                 save_result(inter_decoded, f"{OUTPUT_DIR}repaint_step_{idx:03d}.png")
    #
    # except Exception as e:
    #     print(f"❌ RePaint 采样失败: {e}")
    #     import traceback
    #     traceback.print_exc()
    #     result_repaint = None
    #
    # print()

    # ==================== 保存对比图 ====================
    print("="*70)
    print("7. 保存对比结果")
    print("="*70)

    # 保存原图和掩码
    save_result(img_tensor, f"{OUTPUT_DIR}original.png")

    mask_vis = (mask * 255).astype(np.uint8)
    mask_vis = cv2.cvtColor(mask_vis, cv2.COLOR_GRAY2RGB)
    mask_vis[:, :, 1] = 255  # 绿色显示保留区域
    Image.fromarray(mask_vis).save(f"{OUTPUT_DIR}mask.png")
    print(f"已保存: {OUTPUT_DIR}mask.png")

    # 保存带掩码的原图
    masked_img = img_uint8.copy()
    masked_img[mask == 0] = [0, 0, 255]  # 蓝色显示修复区域
    Image.fromarray(masked_img).save(f"{OUTPUT_DIR}original_masked.png")
    print(f"已保存: {OUTPUT_DIR}original_masked.png")

    # 保存边缘检测结果
    edges_vis = (edges * 255).astype(np.uint8)
    Image.fromarray(edges_vis).save(f"{OUTPUT_DIR}edges.png")
    print(f"已保存: {OUTPUT_DIR}edges.png")

    # 保存控制图（边缘+颜色）
    control_vis = (control * 255).astype(np.uint8)
    Image.fromarray(control_vis).save(f"{OUTPUT_DIR}control.png")
    print(f"已保存: {OUTPUT_DIR}control.png")

    # 保存调试信息
    debug_info = f"""
调试信息
========================================
图像尺寸: {IMAGE_SIZE}x{IMAGE_SIZE}
掩码统计:
  - 保留区域 (mask=1): {(mask==1).sum()} 像素 ({(mask==1).mean()*100:.1f}%)
  - 修复区域 (mask=0): {(mask==0).sum()} 像素 ({(mask==0).mean()*100:.1f}%)

潜在空间:
  - x0_latent shape: {x0_latent.shape}
  - mask_latent shape: {mask_latent.shape}
  - control_tensor shape: {control_tensor.shape}

控制强度: {CONTROL_STRENGTH}
CFG Scale: {CFG_SCALE}
Prompt: {PROMPT}

边缘检测:
  - 非零边缘像素: {(edges>0).sum()} ({(edges>0).mean()*100:.1f}%)
========================================
"""
    with open(f"{OUTPUT_DIR}debug_info.txt", "w", encoding="utf-8") as f:
        f.write(debug_info)
    print(f"已保存: {OUTPUT_DIR}debug_info.txt")

    print()

    # ==================== 总结 ====================
    print("="*70)
    print("✅ 对比完成！")
    print("="*70)
    print(f"\n结果保存在: {OUTPUT_DIR}")
    print("\n📁 输出文件说明:")
    print("\n基础文件:")
    print("  - original.png         : 原始图像")
    print("  - mask.png             : 掩码可视化 (绿色=保留, 黑色=修复)")
    print("  - original_masked.png  : 原图+掩码 (蓝色=修复区域)")
    print("  - edges.png            : 边缘检测结果")
    print("  - control.png          : 控制图 (ControlNet输入)")
    print("\n修复结果:")
    print("  - result_ddim.png      : 标准 DDIM 修复结果")
    print("  - result_repaint.png   : RePaint 重采样修复结果")
    print("\n中间步骤 (用于诊断):")
    print("  - ddim_step_*.png      : DDIM 去噪过程")
    print("  - repaint_step_*.png   : RePaint 重采样过程")
    print("\n调试信息:")
    print("  - debug_info.txt       : 详细参数和统计信息")

    # print("\n性能对比:")
    # print(f"  DDIM 用时:    {ddim_time:.2f} 秒")
    # if 'repaint_time' in locals():
    #     print(f"  RePaint 用时: {repaint_time:.2f} 秒")
    #     print(f"  速度比:       1 : {repaint_time / ddim_time:.2f}")

    print("\n质量对比:")
    print("  请打开生成的图像，观察边界的平滑度和内容的和谐性")
    print("  RePaint 通常在边界处有更好的过渡效果")

    print("\n" + "="*70)
    print("提示: 可以调整参数来平衡质量和速度")
    print("  - 增加 jump_n_sample 可以提高质量但会更慢")
    print("  - 增加 jump_length 可以加快速度但质量可能下降")
    print("="*70 + "\n")


if __name__ == "__main__":
    import os

    # 创建输出目录
    os.makedirs("./comparison_results/", exist_ok=True)

    # 运行对比
    main()
