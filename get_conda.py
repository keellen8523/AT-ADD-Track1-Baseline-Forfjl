import urllib.request
import os
import sys
import ssl

# 1. 精准锁定 Python 3.12 版本的 Linux 独立安装包
target_dir = r"D:\ProgramData\ADD\AT-ADD-Baseline-main\env"
target_file = os.path.join(target_dir, "Miniconda3-py312_24.5.0-0-Linux-x86_64.sh")
url = "https://repo.anaconda.com/miniconda/Miniconda3-py312_24.5.0-0-Linux-x86_64.sh"

os.makedirs(target_dir, exist_ok=True)

print(f"目标保存路径: {target_file}")
print("正在从 Anaconda 官方服务器拉取 3.12 独立包...\n")


def report_progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(100, downloaded * 100 / total_size)
        sys.stdout.write(
            f"\r[下载进度]: {percent:.2f}% ({downloaded / (1024 * 1024):.1f}MB / {total_size / (1024 * 1024):.1f}MB)")
        sys.stdout.flush()


try:
    unverified_context = ssl._create_unverified_context()
    opener = urllib.request.build_opener(urllib.request.HTTPSHandler(context=unverified_context))
    urllib.request.install_opener(opener)

    urllib.request.urlretrieve(url, target_file, reporthook=report_progress)
    print("\n\n>>> [成功] Python 3.12 专用安装包已完美落盘！")

except Exception as e:
    print(f"\n\n>>> [下载失败] 原因: {e}")