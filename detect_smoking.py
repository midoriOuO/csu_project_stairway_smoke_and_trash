
import cv2
import math
import sys
from pathlib import Path
from ultralytics import YOLO


# ==========================
# 可調參數
# ==========================

THRESHOLD = 1.5      # 手腕到鼻距離 / 肩寬，低於此值 = 手在嘴邊
ALARM_FRAMES = 45    # 累積多少幀判定抽菸（30fps 約 1.5 秒）
DECAY = 1            # 手離開嘴時，每幀扣多少分


# ==========================
# 選擇影片來源
# ==========================

if len(sys.argv) > 1:
    source = sys.argv[1]
else:
    source = "videos/smoking/smoke_01.mp4"


# ==========================
# 載入 YOLO 模型
# ==========================

model = YOLO("yolo11n-pose.pt")
cap = cv2.VideoCapture(source)

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30


# ==========================
# 建立輸出影片
# ==========================

from pathlib import Path
out_name = "result_" + Path(source).stem + ".mp4"
out = cv2.VideoWriter(out_name,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (w, h)
)


# 每個追蹤 ID 的累積分數
scores = {}


# ==========================
# 開始影片辨識
# ==========================

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    # YOLO 人體追蹤
    results = model.track(frame, persist=True, verbose=False)

    r = results[0]
    annotated = r.plot()

    # 確認是否有追蹤到人體 ID
    if r.boxes.id is not None:

        ids = r.boxes.id.int().tolist()
        boxes = r.boxes.xyxy.tolist()
        kpts = r.keypoints.data

        # 逐一處理每個人
        for pid, box, person in zip(ids, boxes, kpts):

            nose = person[0]
            l_wrist = person[9]
            r_wrist = person[10]
            l_sh = person[5]
            r_sh = person[6]

            # 計算肩膀寬度
            shoulder_w = math.dist(
                (float(l_sh[0]), float(l_sh[1])),
                (float(r_sh[0]), float(r_sh[1]))
            )

            if shoulder_w < 1 or float(nose[2]) < 0.5:
                continue

            # 計算左手腕與鼻子的距離
            d_l = math.dist(
                (float(l_wrist[0]), float(l_wrist[1])),
                (float(nose[0]), float(nose[1]))
            ) / shoulder_w

            # 計算右手腕與鼻子的距離
            d_r = math.dist(
                (float(r_wrist[0]), float(r_wrist[1])),
                (float(nose[0]), float(nose[1]))
            ) / shoulder_w

            # 取左右手較短的距離
            d = min(d_l, d_r)

            # ==========================
            # 累積 / 衰減分數
            # ==========================

            if d < THRESHOLD:
                scores[pid] = scores.get(pid, 0) + 1

            else:
                scores[pid] = max(
                    0,
                    scores.get(pid, 0) - DECAY
                )

            # 取得人體框座標
            x1, y1, x2, y2 = [int(v) for v in box]

            # ==========================
            # 判斷是否達到警告門檻
            # ==========================

            if scores[pid] >= ALARM_FRAMES:

                # 判定抽菸：紅框 + 警告文字
                cv2.rectangle(
                    annotated,
                    (x1, y1),
                    (x2, y2),
                    (0, 0, 255),
                    3
                )

                cv2.putText(
                    annotated,
                    "SMOKING DETECTED!",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2
                )

            else:

                # 顯示目前分數方便除錯
                pct = int(
                    scores[pid] / ALARM_FRAMES * 100
                )

                cv2.putText(
                    annotated,
                    "d=%.2f %d%%" % (d, pct),
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

    # ==========================
    # 顯示及儲存辨識結果
    # ==========================

    out.write(annotated)

    cv2.imshow(
        "Smoking Detection - press Q to quit",
        annotated
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================
# 釋放資源
# ==========================

cap.release()
out.release()
cv2.destroyAllWindows()

print("Done! Output saved to", out_name)
