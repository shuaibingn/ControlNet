"""
下载 HED 模型文件（修复版）
使用直接下载链接和更好的错误处理
"""
import os
import sys
from pathlib import Path

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False
    print("⚠️  未安装 requests 库，将使用 urllib")

# 创建目录
hed_dir = Path("annotator/hed")
hed_dir.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("HED 模型文件下载工具（修复版）")
print("=" * 70)

# 文件信息
files_info = {
    "deploy.prototxt": {
        "url": "https://raw.githubusercontent.com/s9xie/hed/master/examples/hed/deploy.prototxt",
        "size": 3000,  # 约 3KB
        "alt_url": None
    },
    "hed_pretrained_bsds.caffemodel": {
        "url": "https://vcl.ucsd.edu/hed/hed_pretrained_bsds.caffemodel",
        "size": 56000000,  # 约 56MB
        "alt_url": "http://vcl.ucsd.edu/hed/hed_pretrained_bsds.caffemodel"
    }
}


def download_with_requests(url, filepath):
    """使用 requests 下载文件"""
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()

    total_size = int(response.headers.get('content-length', 0))

    with open(filepath, 'wb') as f:
        if total_size == 0:
            f.write(response.content)
            return

        downloaded = 0
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                percent = (downloaded / total_size) * 100
                mb_downloaded = downloaded / 1024 / 1024
                mb_total = total_size / 1024 / 1024
                print(f"\r   进度: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)", end="")
        print()  # 换行


def download_with_urllib(url, filepath):
    """使用 urllib 下载文件"""
    import urllib.request

    def show_progress(block_num, block_size, total_size):
        downloaded = block_num * block_size
        if total_size > 0:
            percent = min(downloaded * 100 / total_size, 100)
            mb_downloaded = downloaded / 1024 / 1024
            mb_total = total_size / 1024 / 1024
            print(f"\r   进度: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)", end="")

    urllib.request.urlretrieve(url, filepath, reporthook=show_progress)
    print()  # 换行


def verify_file(filepath, expected_size):
    """验证文件大小"""
    if not filepath.exists():
        return False, "文件不存在"

    actual_size = filepath.stat().st_size

    # 允许 10% 的误差
    if actual_size < expected_size * 0.9:
        return False, f"文件太小 ({actual_size} bytes，期望 ~{expected_size} bytes)"

    return True, f"{actual_size / 1024 / 1024:.2f} MB"


# 下载文件
for filename, info in files_info.items():
    filepath = hed_dir / filename

    # 检查是否已存在
    if filepath.exists():
        is_valid, msg = verify_file(filepath, info['size'])
        if is_valid:
            print(f"\n✅ {filename}")
            print(f"   已存在，大小: {msg}")
            continue
        else:
            print(f"\n⚠️  {filename} 存在但损坏: {msg}")
            print(f"   删除并重新下载...")
            filepath.unlink()

    print(f"\n⬇️  下载 {filename}...")
    print(f"   URL: {info['url']}")

    success = False
    urls_to_try = [info['url']]
    if info['alt_url']:
        urls_to_try.append(info['alt_url'])

    for url in urls_to_try:
        try:
            if HAS_REQUESTS:
                download_with_requests(url, filepath)
            else:
                download_with_urllib(url, filepath)

            # 验证下载
            is_valid, msg = verify_file(filepath, info['size'])
            if is_valid:
                print(f"   ✅ 下载完成: {msg}")
                success = True
                break
            else:
                print(f"   ❌ 验证失败: {msg}")
                if filepath.exists():
                    filepath.unlink()

        except Exception as e:
            print(f"   ❌ 下载失败: {e}")
            if filepath.exists():
                filepath.unlink()

    if not success:
        print(f"\n   ❌ {filename} 下载失败")
        print(f"\n   请手动下载:")
        for i, url in enumerate(urls_to_try, 1):
            print(f"   方法 {i}: {url}")
        print(f"   保存到: {filepath.absolute()}")

print("\n" + "=" * 70)
print("下载完成！")
print("=" * 70)

# 最终验证
print("\n文件检查:")
all_ok = True
for filename, info in files_info.items():
    filepath = hed_dir / filename
    is_valid, msg = verify_file(filepath, info['size'])

    if is_valid:
        print(f"  ✅ {filename} ({msg})")
    else:
        print(f"  ❌ {filename} - {msg}")
        all_ok = False

if all_ok:
    print("\n✅ 所有文件准备就绪！")
    print("\n现在可以运行:")
    print("  python gradio_object_removal.py")
    sys.exit(0)
else:
    print("\n❌ 部分文件缺失或损坏")
    print("\n请参考 HED_MODEL_SETUP.md 了解手动下载方法")
    sys.exit(1)
