# ControlNet 图像修复 - 5 分钟快速开始

## 🎯 最快的使用方法

### 步骤 1: 准备测试数据（30 秒）

```bash
# 使用项目自带的测试图像
python create_test_data.py \
    --input test_imgs/dog.png \
    --output_dir my_test \
    --mask_type center \
    --mask_ratio 0.4
```

**输出**:
- `my_test/dog_original.png` - 原始图像
- `my_test/dog_mask.png` - 掩码
- `my_test/dog_masked.png` - 被遮挡的图像

---

### 步骤 2: 运行修复（5-7 秒）

```bash
python inpaint_simple.py \
    --masked_img my_test/dog_masked.png \
    --mask my_test/dog_mask.png \
    --prompt "a cute dog on grass"
```

**输出**: `inpaint_results/dog_masked_inpainted.png`

---

### 步骤 3: 查看结果

打开 `inpaint_results/` 目录，查看：
- `dog_masked_inpainted.png` - 修复结果 ✨
- `edges.png` - 使用的边缘控制
- `input_mask.png` - 输入掩码
- `input_masked.png` - 输入图像

---

## 🚀 完整流程示例

### 示例 1: 修复人脸照片

```bash
# 1. 准备数据
python create_test_data.py \
    --input test_imgs/man.png \
    --mask_type center \
    --mask_ratio 0.3

# 2. 修复
python inpaint_simple.py \
    --masked_img test_data/man_masked.png \
    --mask test_data/man_mask.png \
    --prompt "professional portrait, natural lighting"

# 结果在 inpaint_results/ 目录
```

---

### 示例 2: 移除物体

```bash
# 1. 准备数据（使用随机涂抹掩码）
python create_test_data.py \
    --input test_imgs/room.png \
    --mask_type random \
    --num_strokes 3 \
    --stroke_width 60

# 2. 修复
python inpaint_simple.py \
    --masked_img test_data/room_masked.png \
    --mask test_data/room_mask.png \
    --prompt "modern interior, clean, minimalist"
```

---

### 示例 3: 扩展图像

```bash
# 1. 准备数据（下半部分）
python create_test_data.py \
    --input test_imgs/building.png \
    --mask_type bottom

# 2. 修复（扩展下半部分）
python inpaint_simple.py \
    --masked_img test_data/building_masked.png \
    --mask test_data/building_mask.png \
    --prompt "modern architecture, blue sky"
```

---

## 💻 Windows 用户快速启动

### 方法 1: 使用批处理文件

```batch
REM 双击运行，按提示输入路径
run_inpaint.bat

REM 或直接指定参数
run_inpaint.bat "my_test\dog_masked.png" "my_test\dog_mask.png" "a cute dog"
```

### 方法 2: 拖放

1. 创建 `masked.png` 和 `mask.png`
2. 双击 `run_inpaint.bat`
3. 输入文件路径
4. 等待完成

---

## 🎨 实际应用案例

### 案例 1: 照片修复

**场景**: 老照片有划痕和污渍

```bash
# 1. 在 Photoshop 中用黑白画笔标记污渍区域，保存为 mask.png
# 2. 保存原图为 photo.png

python inpaint_simple.py \
    --masked_img photo.png \
    --mask mask.png \
    --prompt "vintage photograph, restored, high quality" \
    --steps 100
```

---

### 案例 2: 移除路人

**场景**: 风景照中有不想要的路人

```bash
# 1. 用图像软件涂黑路人位置，保存掩码
# 2. 运行修复

python inpaint_simple.py \
    --masked_img landscape_with_people.png \
    --mask people_mask.png \
    --prompt "beautiful landscape, no people, natural" \
    --steps 50 \
    --cfg_scale 12.0
```

---

### 案例 3: 创意编辑

**场景**: 替换物体

```bash
# 1. 涂黑要替换的物体
# 2. 用新的描述修复

python inpaint_simple.py \
    --masked_img scene.png \
    --mask object_mask.png \
    --prompt "a beautiful flower vase instead" \
    --steps 50
```

---

## 📋 工作流程

```
原始图像
   │
   ▼
创建掩码（标记修复区域）
   │
   ▼
生成 masked_img（可选）
   │
   ▼
运行 inpaint_simple.py
   │
   ▼
获得修复结果
   │
   ▼
（如不满意）调整参数重试
```

---

## 🎛️ 快速参数调整

### 质量不够好？

```bash
# 增加步数
--steps 100

# 增强文本引导
--cfg_scale 12.0

# 更详细的提示
--prompt "high quality, professional, detailed, 8k"
```

### 边界不自然？

```bash
# 降低 CFG
--cfg_scale 7.0

# 不使用边缘控制
--no_control

# 增加步数
--steps 100
```

### 速度太慢？

```bash
# 减少步数
--steps 20

# 减小尺寸
--image_size 256
```

---

## 🔧 故障排查

### 问题 1: "FileNotFoundError: model not found"

**解决**: 确保模型文件存在
```bash
ls models/control_sd15_canny.pth
ls models/cldm_v15.yaml
```

### 问题 2: "CUDA out of memory"

**解决**: 降低图像尺寸或减少步数
```bash
--image_size 256 --steps 20
```

### 问题 3: 结果全黑或全白

**解决**: 检查掩码是否正确（白色=保留，黑色=修复）

### 问题 4: 修复区域完全没变化

**解决**: 
1. 检查掩码是否为黑色（0）在修复区域
2. 尝试增加 CFG scale: `--cfg_scale 12.0`

---

## 📚 下一步

- 📖 阅读详细文档: [INPAINT_SIMPLE_USAGE.md](INPAINT_SIMPLE_USAGE.md)
- 🎓 学习原理: [controlnet_inpainting_explained.md](docs/controlnet_inpainting_explained.md)
- ⚖️ 了解缺点: [CONTROLNET_LIMITATIONS_SUMMARY.md](CONTROLNET_LIMITATIONS_SUMMARY.md)
- 🔄 对比方法: [METHOD_COMPARISON.md](METHOD_COMPARISON.md)

---

## 💡 小技巧

1. **先用小步数预览**（20 步）→ 满意后用大步数精修（100 步）
2. **文本提示要具体**：描述风格、颜色、光照等
3. **掩码不要太大**：< 50% 效果最好
4. **多试几次**：改变 seed 可以得到不同结果

---

**就是这么简单！开始创作吧！** 🎨✨

