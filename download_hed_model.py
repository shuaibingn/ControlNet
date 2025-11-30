"""
下载 HED 模型文件
"""
import os
import urllib.request
from pathlib import Path

# 创建目录
hed_dir = Path("annotator/hed")
hed_dir.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("下载 HED 边缘检测模型文件")
print("=" * 60)

# 文件 URL
files = {
    "deploy.prototxt": "https://raw.githubusercontent.com/s9xie/hed/master/examples/hed/deploy.prototxt",
    "hed_pretrained_bsds.caffemodel": "http://vcl.ucsd.edu/hed/hed_pretrained_bsds.caffemodel"
}

for filename, url in files.items():
    filepath = hed_dir / filename

    if filepath.exists():
        print(f"\n✅ {filename} 已存在，跳过")
        continue

    print(f"\n⬇️  下载 {filename}...")
    print(f"   URL: {url}")

    try:
        # 下载进度回调
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                percent = min(downloaded * 100 / total_size, 100)
                mb_downloaded = downloaded / 1024 / 1024
                mb_total = total_size / 1024 / 1024
                print(f"\r   进度: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)", end="")

        urllib.request.urlretrieve(url, filepath, reporthook=show_progress)
        print(f"\n   ✅ {filename} 下载完成")

    except Exception as e:
        print(f"\n   ❌ 下载失败: {e}")
        print(f"\n   请手动下载:")
        print(f"   1. 访问: {url}")
        print(f"   2. 保存到: {filepath}")

print("\n" + "=" * 60)
print("下载完成！")
print("=" * 60)

# 验证文件
print("\n文件检查:")
for filename in files.keys():
    filepath = hed_dir / filename
    if filepath.exists():
        size = filepath.stat().st_size
        size_mb = size / 1024 / 1024
        print(f"  ✅ {filename} ({size_mb:.2f} MB)")
    else:
        print(f"  ❌ {filename} 缺失")
