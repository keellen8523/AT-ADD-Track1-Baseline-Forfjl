import csv
import os

# 物理死锁到你刚刚生成的 Track 1 概率文件上
input_csv = "/media/chenxiaoxia/69453129-3545-418a-9067-8858849f6baf/room/room/keellen/AT-ADD/models/try/result/atadd-track1_logits.csv"
#input_csv = r"D:\ProgramData\ADD\AT-ADD-Baseline-main\models\try0608\result\atadd-track1_logits.csv"
base_path = os.path.dirname(input_csv)
output_csv = os.path.join(base_path, "predict.csv")
threshold = 0.78

with open(input_csv, "r", encoding="utf-8-sig", newline="") as fin, \
     open(output_csv, "w", encoding="utf-8", newline="") as fout:

    reader = csv.DictReader(fin)
    writer = csv.writer(fout)

    writer.writerow(["name", "predict"])

    for row in reader:
        name = row["name"].strip()
        score = float(row["score"])
        predict = "real" if score >= threshold else "fake"
        writer.writerow([name, predict])

print(f"Done. Saved to {output_csv}")
