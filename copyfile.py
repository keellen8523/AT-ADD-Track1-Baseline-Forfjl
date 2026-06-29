import os

# 指定目录路径
folder_path = r"/media/chenxiaoxia/69453129-3545-418a-9067-8858849f6baf/room/room/keellen/AT-ADD"

# 获取目录下的所有文件并排序
files = sorted(os.listdir(folder_path))

# 输出到 txt 文件
output_file = "file_list.txt"
with open(output_file, "w", encoding="utf-8") as f:
    for filename in files:
        f.write(filename + "\n")

print(f"文件列表已保存到 {output_file}")
