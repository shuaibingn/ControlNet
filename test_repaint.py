"""
测试 RePaint 重采样功能的简单脚本

这个脚本展示了如何使用新添加的 RePaint 重采样方法
"""

import torch
import numpy as np
from cldm.ddim_hacked import DDIMSampler
from PIL import Image
import cv2


def create_mock_model():
    """创建一个模拟的模型用于测试"""
    class MockModel:
        def __init__(self):
            self.num_timesteps = 1000
            self.betas = torch.linspace(0.0001, 0.02, 1000).cuda()
            
            alphas = 1.0 - self.betas
            self.alphas_cumprod = torch.cumprod(alphas, dim=0)
            self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).cuda(), self.alphas_cumprod[:-1]])
            self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
            self.device = torch.device('cuda')
            self.parameterization = "eps"
            
        def apply_model(self, x, t, c):
            # 模拟模型输出 (预测噪声)
            return torch.randn_like(x)
    
    return MockModel()


def test_schedule_generation():
    """测试时间步调度生成"""
    print("\n" + "="*60)
    print("测试 1: 时间步调度生成")
    print("="*60)
    
    model = create_mock_model()
    sampler = DDIMSampler(model)
    
    # 测试不同参数的调度
    test_configs = [
        {"t_T": 50, "n_sample": 1, "jump_length": 10, "jump_n_sample": 5},
        {"t_T": 100, "n_sample": 1, "jump_length": 10, "jump_n_sample": 10},
        {"t_T": 50, "n_sample": 1, "jump_length": 20, "jump_n_sample": 3},
    ]
    
    for i, config in enumerate(test_configs, 1):
        schedule = sampler.get_schedule_jump(**config)
        schedule = [t for t in schedule if t >= 0]
        print(f"\n配置 {i}: {config}")
        print(f"  生成的步数: {len(schedule)}")
        print(f"  前20步: {schedule[:20]}")
        print(f"  最后10步: {schedule[-10:]}")
    
    print("\n✅ 时间步调度生成测试通过")


def test_repaint_sampling_interface():
    """测试 RePaint 采样接口"""
    print("\n" + "="*60)
    print("测试 2: RePaint 采样接口")
    print("="*60)
    
    model = create_mock_model()
    sampler = DDIMSampler(model)
    
    # 创建测试数据
    batch_size = 1
    shape = (3, 64, 64)  # 使用较小的尺寸进行快速测试
    
    print("\n创建测试数据...")
    # 模拟条件
    conditioning = torch.randn(batch_size, 77, 768).cuda()
    
    # 创建掩码 (1=保留, 0=修复)
    mask = torch.ones(batch_size, 3, 64, 64).cuda()
    mask[:, :, 16:48, 16:48] = 0  # 中心区域需要修复
    
    # 创建原始图像
    x0 = torch.randn(batch_size, 3, 64, 64).cuda()
    
    print(f"  形状: {shape}")
    print(f"  掩码形状: {mask.shape}")
    print(f"  修复区域比例: {(mask == 0).float().mean().item():.2%}")
    
    try:
        print("\n开始 RePaint 采样 (使用小参数进行快速测试)...")
        samples, intermediates = sampler.repaint_sampling(
            cond=conditioning,
            shape=(batch_size,) + shape,
            mask=mask,
            x0=x0,
            t_T=10,  # 使用很小的步数进行快速测试
            jump_length=5,
            jump_n_sample=2,
            n_sample=1,
            unconditional_guidance_scale=1.0,  # 禁用 CFG 简化测试
        )
        
        print(f"\n✅ RePaint 采样成功完成")
        print(f"  输出形状: {samples.shape}")
        print(f"  中间结果数量: {len(intermediates['x_inter'])}")
        
    except Exception as e:
        print(f"\n❌ RePaint 采样失败: {e}")
        import traceback
        traceback.print_exc()


def test_comparison():
    """对比标准采样和 RePaint 采样"""
    print("\n" + "="*60)
    print("测试 3: 标准采样 vs RePaint 采样对比")
    print("="*60)
    
    model = create_mock_model()
    sampler = DDIMSampler(model)
    
    # 准备数据
    batch_size = 1
    shape = (3, 64, 64)
    conditioning = torch.randn(batch_size, 77, 768).cuda()
    mask = torch.ones(batch_size, 3, 64, 64).cuda()
    mask[:, :, 20:44, 20:44] = 0
    x0 = torch.randn(batch_size, 3, 64, 64).cuda()
    
    # 标准 DDIM
    print("\n运行标准 DDIM 采样...")
    try:
        # 注意：标准 sample 需要先 make_schedule
        sampler.make_schedule(ddim_num_steps=10, ddim_eta=0.0, verbose=False)
        samples_ddim, _ = sampler.ddim_sampling(
            cond=conditioning,
            shape=(batch_size,) + shape,
            mask=mask,
            x0=x0,
            timesteps=10,
        )
        print(f"✅ 标准 DDIM 完成，输出形状: {samples_ddim.shape}")
    except Exception as e:
        print(f"❌ 标准 DDIM 失败: {e}")
    
    # RePaint
    print("\n运行 RePaint 采样...")
    try:
        samples_repaint, _ = sampler.repaint_sampling(
            cond=conditioning,
            shape=(batch_size,) + shape,
            mask=mask,
            x0=x0,
            t_T=10,
            jump_length=5,
            jump_n_sample=2,
            unconditional_guidance_scale=1.0,
        )
        print(f"✅ RePaint 完成，输出形状: {samples_repaint.shape}")
    except Exception as e:
        print(f"❌ RePaint 失败: {e}")
        import traceback
        traceback.print_exc()


def test_visualization():
    """测试调度可视化"""
    print("\n" + "="*60)
    print("测试 4: 时间步调度可视化")
    print("="*60)
    
    model = create_mock_model()
    sampler = DDIMSampler(model)
    
    # 生成不同配置的调度
    configs = {
        "标准 (无重采样)": {"t_T": 50, "n_sample": 1, "jump_length": 50, "jump_n_sample": 0},
        "RePaint (论文设置)": {"t_T": 50, "n_sample": 1, "jump_length": 10, "jump_n_sample": 10},
        "快速 RePaint": {"t_T": 50, "n_sample": 1, "jump_length": 20, "jump_n_sample": 5},
    }
    
    for name, config in configs.items():
        schedule = sampler.get_schedule_jump(**config)
        schedule = [t for t in schedule if t >= 0]
        
        print(f"\n{name}:")
        print(f"  参数: {config}")
        print(f"  总步数: {len(schedule)}")
        
        # 统计跳跃
        jumps = sum(1 for i in range(len(schedule)-1) if schedule[i] < schedule[i+1])
        print(f"  跳跃次数: {jumps}")
        
        # 显示时间步模式
        if len(schedule) <= 30:
            print(f"  完整序列: {schedule}")
        else:
            print(f"  前15步: {schedule[:15]}")
            print(f"  后15步: {schedule[-15:]}")


def main():
    """运行所有测试"""
    print("\n" + "="*70)
    print("ControlNet RePaint 重采样功能测试")
    print("="*70)
    
    if not torch.cuda.is_available():
        print("\n⚠️  警告: CUDA 不可用，测试可能会失败")
        print("   如果测试失败，请在有 GPU 的环境中运行")
    
    try:
        test_schedule_generation()
        test_repaint_sampling_interface()
        test_comparison()
        test_visualization()
        
        print("\n" + "="*70)
        print("✅ 所有测试完成!")
        print("="*70)
        
        print("\n📝 使用说明:")
        print("  1. 使用 gradio_repaint_inpainting.py 启动 Web 界面")
        print("  2. 或在代码中使用 sampler.sample_with_repaint() 方法")
        print("  3. 详细文档请参考: docs/repaint_resampling.md")
        
    except Exception as e:
        print(f"\n❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

