
import csv

data = {"smoking": [], "normal": []}
per_video = {}

# 讀取 CSV 資料
with open("data/keypoints.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        d_min = min(
            float(row["d_left"]),
            float(row["d_right"])
        )

        data[row["label"]].append(d_min)

        key = (row["label"], row["video"])
        per_video.setdefault(key, []).append(d_min)


# 設定不同的距離門檻
thresholds = [0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0]

print("=" * 60)
print("threshold sweep (percentage of frames with d < threshold)")
print("=" * 60)

# 建立表格標題
header = "label " + "".join(" <%.1f " % t for t in thresholds)
print(header)

# 統計不同門檻下的比例
for label in ["smoking", "normal"]:
    vals = data[label]

    if not vals:
        print("%-10s no data" % label)
        continue

    line = "%-10s " % label

    for t in thresholds:
        pct = sum(1 for v in vals if v < t) / len(vals) * 100
        line += " %5.1f%%" % pct

    print(line)


# 顯示各影片統計資料
print()
print("=" * 60)
print("per-video statistics")
print("=" * 60)

for (label, video), vals in sorted(per_video.items()):
    vals_sorted = sorted(vals)

    p10 = vals_sorted[int(len(vals_sorted) * 0.10)]
    avg = sum(vals) / len(vals)

    print(
        "%-10s %-20s frames=%4d avg=%.2f min=%.2f p10=%.2f"
        % (label, video, len(vals), avg, min(vals), p10)
    )
