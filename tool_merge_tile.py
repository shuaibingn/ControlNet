"""
将 ControlNet v1.1 Tile 权重与 SD v1.5 基础模型合并

用法：
python tool_merge_tile.py

需要的文件：
- ./models/control_sd15_hed.pth (或其他已有的完整 ControlNet 模型)
- ./models/control_v11f1e_sd15_tile.pth (Tile 权重)

输出：
- ./models/control_sd15_tile_merged.pth
"""

import torch
import os

# 配置
BASE_MODEL = './models/control_sd15_hed.pth'  # 使用已有的完整模型作为基础
TILE_WEIGHTS = './models/control_v11f1e_sd15_tile.pth'
OUTPUT_PATH = './models/control_sd15_tile_merged.pth'

print("=" * 60)
print("ControlNet Tile 模型合并工具")
print("=" * 60)

# 检查文件
if not os.path.exists(BASE_MODEL):
    print(f"❌ 基础模型不存在: {BASE_MODEL}")
    print("请确保有一个完整的 ControlNet 模型（如 control_sd15_hed.pth）")
    exit(1)

if not os.path.exists(TILE_WEIGHTS):
    print(f"❌ Tile 权重不存在: {TILE_WEIGHTS}")
    print("请先下载 Tile 权重")
    exit(1)

if os.path.exists(OUTPUT_PATH):
    print(f"⚠️ 输出文件已存在: {OUTPUT_PATH}")
    response = input("是否覆盖？(y/n): ")
    if response.lower() != 'y':
        exit(0)

print(f"\n📦 加载基础模型: {BASE_MODEL}")
base_state_dict = torch.load(BASE_MODEL, map_location='cpu')

print(f"📦 加载 Tile 权重: {TILE_WEIGHTS}")
tile_state_dict = torch.load(TILE_WEIGHTS, map_location='cpu')

# 检查 tile 权重的 key 格式
print("\n📋 分析 Tile 权重结构...")
tile_keys = list(tile_state_dict.keys())
print(f"   Tile 权重共 {len(tile_keys)} 个 key")
if tile_keys:
    print(f"   示例 key: {tile_keys[0]}")

# 检查 base 模型的 key 格式
base_keys = list(base_state_dict.keys())
print(f"   基础模型共 {len(base_keys)} 个 key")

# 找出 control_model 相关的 key
control_keys_in_base = [k for k in base_keys if k.startswith('control_model.')]
print(f"   基础模型中 control_model 相关 key: {len(control_keys_in_base)} 个")

# 统计
replaced_count = 0
not_found_count = 0

print("\n🔄 正在合并权重...")

# 替换 control_model 相关的权重
for tile_key in tile_state_dict.keys():
    # 构建在基础模型中的 key
    # Tile 权重可能是 "control_model.xxx" 或 "xxx" 格式
    if tile_key.startswith('control_model.'):
        base_key = tile_key
    else:
        base_key = f"control_model.{tile_key}"

    if base_key in base_state_dict:
        # 检查形状是否匹配
        if base_state_dict[base_key].shape == tile_state_dict[tile_key].shape:
            base_state_dict[base_key] = tile_state_dict[tile_key].clone()
            replaced_count += 1
        else:
            print(f"  ⚠️ 形状不匹配: {base_key}")
            print(f"      基础: {base_state_dict[base_key].shape}")
            print(f"      Tile: {tile_state_dict[tile_key].shape}")
            not_found_count += 1
    else:
        # 尝试直接匹配
        if tile_key in base_state_dict:
            if base_state_dict[tile_key].shape == tile_state_dict[tile_key].shape:
                base_state_dict[tile_key] = tile_state_dict[tile_key].clone()
                replaced_count += 1
            else:
                not_found_count += 1
        else:
            not_found_count += 1

print(f"\n✅ 替换了 {replaced_count} 个权重")
if not_found_count > 0:
    print(f"⚠️ {not_found_count} 个权重未匹配或形状不同")

print(f"\n💾 保存合并后的模型: {OUTPUT_PATH}")
torch.save(base_state_dict, OUTPUT_PATH)

file_size = os.path.getsize(OUTPUT_PATH) / (1024 * 1024 * 1024)
print(f"   文件大小: {file_size:.2f} GB")

print("\n✅ 完成！")
print(f"现在可以运行: python gradio_tile_enhance.py")
