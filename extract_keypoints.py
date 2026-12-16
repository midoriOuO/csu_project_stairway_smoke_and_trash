
import cv2
import csv
import math
from pathlib import Path
from ultralytics import YOLO

# 建立資料夾
Path("data").mkdir(exist_ok=True)
Path("videos/smoking").mkdir(parents=True, exist_ok=True)
Path("videos/normal").mkdir(parents=True, exist_ok=True)

# 載入 YOLO 姿態辨識模型
model = YOLO("yolo11n-pose.pt")

# 支援的影片格式
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".MP4", ".MOV")


# 影片特徵擷取函式
def extract(video_path, label, writer):
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"⚠ 無法開啟影片：{video_path}")
        return

    frame_idx = 0

    while True:
        ret, frame = cap.read()

        if not ret:
            break

        results = model(frame, verbose=False)

        for person in results[0].keypoints.data:
            nose = person[0]
            l_wrist = person[9]
            r_wrist = person[10]
            l_shoulder = person[5]
            r_shoulder = person[6]

            # 計算肩膀寬度
            shoulder_w = math.dist(
                (float(l_shoulder[0]), float(l_shoulder[1])),
                (float(r_shoulder[0]), float(r_shoulder[1])),
            )

            if shoulder_w < 1 or float(nose[2]) < 0.5:
                continue

            # 計算左手腕與鼻子的距離
            d_left = math.dist(
                (float(l_wrist[0]), float(l_wrist[1])),
                (float(nose[0]), float(nose[1])),
            ) / shoulder_w

            # 計算右手腕與鼻子的距離
            d_right = math.dist(
                (float(r_wrist[0]), float(r_wrist[1])),
                (float(nose[0]), float(nose[1])),
            ) / shoulder_w

            # 寫入 CSV
            writer.writerow([
                video_path.name,
                frame_idx,
                label,
                round(d_left, 3),
                round(d_right, 3)
            ])

        frame_idx += 1

    cap.release()

    print(f"完成：{video_path.name}（{frame_idx} 幀）")


# 建立 CSV 檔案並寫入標題
with open("data/keypoints.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)

    writer.writerow([
        "video",
        "frame",
        "label",
        "d_left",
        "d_right"
    ])

    # 取得吸菸影片
    smoking_videos = [
        p for p in Path("videos/smoking").iterdir()
        if p.suffix in VIDEO_EXTS
    ]

    # 取得正常影片
    normal_videos = [
        p for p in Path("videos/normal").iterdir()
        if p.suffix in VIDEO_EXTS
    ]

    # 檢查是否有影片
    if not smoking_videos and not normal_videos:
        print("⚠ 找不到任何影片！請把影片放入 videos/smoking 或 videos/normal")

    # 擷取吸菸影片特徵
    for v in smoking_videos:
        extract(v, "smoking", writer)

    # 擷取正常影片特徵
    for v in normal_videos:
        extract(v, "normal", writer)


print("全部完成！資料存在 data/keypoints.csv")
