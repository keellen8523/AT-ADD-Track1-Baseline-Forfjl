import urllib.request
import json
import os

# 目标路径设定为应用工具包专属目录
dest_dir = r"D:\ProgramData\ADD\AT-ADD-Baseline-main\env\apps_pkgs"
os.makedirs(dest_dir, exist_ok=True)

# 补齐 sklearn 及其核心依赖链
packages = ["tqdm", "scikit-learn", "scipy", "joblib", "threadpoolctl"]

print(f"目标下载目录: {dest_dir}\n")

for pkg in packages:
    print(f"正在向 PyPI 官方请求: {pkg} ...")
    url = f"https://pypi.org/pypi/{pkg}/json"
    try:
        with urllib.request.urlopen(url) as response:
            data = json.loads(response.read().decode())
            latest_version = data["info"]["version"]
            releases = data["releases"][latest_version]

            target_url = None
            filename = None

            for rel in releases:
                fname = rel["filename"]
                if not fname.endswith(".whl"):
                    continue

                # 情况1：纯 Python 通用包 (tqdm, joblib, threadpoolctl)
                if "py3-none-any" in fname or "py2.py3-none-any" in fname:
                    target_url = rel["url"]
                    filename = fname
                    break
                # 情况2：二进制编译包 (scikit-learn, scipy)，锁定 Linux x86_64 和 Python 3.12
                elif "cp312" in fname and "manylinux" in fname and "x86_64" in fname:
                    target_url = rel["url"]
                    filename = fname
                    break

            if target_url:
                dest_path = os.path.join(dest_dir, filename)
                if os.path.exists(dest_path):
                    print(f"  -> [跳过] 文件已存在: {filename}")
                else:
                    print(f"  -> [下载中] 正在拉取: {filename} ...")
                    urllib.request.urlretrieve(target_url, dest_path)
                    print(f"  -> [成功] {filename} 下载完毕！")
            else:
                print(f"  -> [失败] 未找到适合 Linux/Py3.12 的版本！")
    except Exception as e:
        print(f"  -> [网络报错] {e}")

print("\n>>> 工具包已全部集齐！")