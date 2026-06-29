import urllib.request
import json
import os

dest_dir = r"D:\ProgramData\ADD\AT-ADD-Baseline-main\env\nvidia_pkgs"
os.makedirs(dest_dir, exist_ok=True)
pkg = "nvidia-nvjitlink-cu12"

print(f"正在拉取最后一个依赖: {pkg} ...")
url = f"https://pypi.org/pypi/{pkg}/json"
with urllib.request.urlopen(url) as response:
    data = json.loads(response.read().decode())
    for rel in data["releases"][data["info"]["version"]]:
        fname = rel["filename"]
        if fname.endswith(".whl") and "manylinux" in fname and "x86_64" in fname:
            urllib.request.urlretrieve(rel["url"], os.path.join(dest_dir, fname))
            print(f"-> {fname} 下载完毕！")
            break