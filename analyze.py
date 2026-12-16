
import csv

data = {"smoking": [], "normal": []}

# 讀取 CSV 資料
with open("data/keypoints.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        d_min = min(
            float(row["d_left"]),
            float(row["d_right"])
        )
        data[row["label"]].append(d_min)

# 輸出統計結果
print("=" * 50)

for label in ["smoking", "normal"]:
    vals = data[label]

    if not vals:
        print(label, ": no data")
        continue

    # 計算平均距離
    avg = sum(vals) / len(vals)

    # 計算手部接近嘴巴的比例
    near_04 = sum(1 for v in vals if v < 0.4) / len(vals) * 100
    near_05 = sum(1 for v in vals if v < 0.5) / len(vals) * 100
    near_06 = sum(1 for v in vals if v < 0.6) / len(vals) * 100

    # 顯示統計結果
    print("label:", label)
    print(" frames:", len(vals))
    print(" avg distance: %.3f" % avg)
    print(" min distance: %.3f" % min(vals))
    print(" hand near mouth (d < 0.4): %.1f%%" % near_04)
    print(" hand near mouth (d < 0.5): %.1f%%" % near_05)
    print(" hand near mouth (d < 0.6): %.1f%%" % near_06)
    print("-" * 50)
