
import cv2
import math
import sys
import time
import datetime
from pathlib import Path
from ultralytics import YOLO

# ==========================
# 可調參數（以實測 14 FPS 設計）
# ==========================
ENTER_T = 1.5  # 進入「靠近」的門檻
EXIT_T = 2.0  # 離開「靠近」的門檻（遲滯區間）
PUFF_MIN_FRAMES = 7  # 一次吸菸動作最短幀數（約 0.5 秒）
PUFF_MAX_FRAMES = 70  # 一次吸菸動作最長幀數（約 5 秒，超過=摀嘴）
GAP_MIN_FRAMES = 7  # 手離開多少幀才算「真的放下」（約 0.5 秒）
PUFF_WINDOW = 45  # 觀察時間窗（秒）
PUFF_COUNT = 2  # 時間窗內幾次 puff → 判定抽菸
COOLDOWN_SEC = 30  # 存證冷卻秒數

if len(sys.argv) > 1:
    source = sys.argv[1]
else:
    source = "0"

IS_CAMERA = source.isdigit()

if IS_CAMERA:
    source = int(source)

model = YOLO("yolo11n-pose.pt")
cap = cv2.VideoCapture(source)

if not cap.isOpened():
    print("ERROR: cannot open source:", source)
    sys.exit()

w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

out = None
out_name = None

if not IS_CAMERA:
    out_name = "result_" + Path(str(source)).stem + ".mp4"

    out = cv2.VideoWriter(
        out_name,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h)
    )

state = {}  # 每個 ID 的狀態："far" 或 "near"
near_frames = {}  # 本次靠近已持續幾幀
far_frames = {}  # 連續離開幾幀
puff_times = {}  # puff 時間紀錄
last_evidence = {}  # 上次存證時間

frame_count = 0
t0 = time.time()

while cap.isOpened():
    ret, frame = cap.read()

    if not ret:
        break

    results = model.track(frame, persist=True, verbose=False)
    r = results[0]
    annotated = r.plot()

    if r.boxes.id is not None:
        ids = r.boxes.id.int().tolist()
        boxes = r.boxes.xyxy.tolist()
        kpts = r.keypoints.data

        for pid, box, person in zip(ids, boxes, kpts):
            nose = person[0]
            l_wrist = person[9]
            r_wrist = person[10]
            l_sh = person[5]
            r_sh = person[6]

            shoulder_w = math.dist(
                (float(l_sh[0]), float(l_sh[1])),
                (float(r_sh[0]), float(r_sh[1]))
            )

            if shoulder_w < 1 or float(nose[2]) < 0.5:
                continue

            d_l = 999.0
            d_r = 999.0

            if float(l_wrist[2]) > 0.5:
                d_l = math.dist(
                    (float(l_wrist[0]), float(l_wrist[1])),
                    (float(nose[0]), float(nose[1]))
                ) / shoulder_w

            if float(r_wrist[2]) > 0.5:
                d_r = math.dist(
                    (float(r_wrist[0]), float(r_wrist[1])),
                    (float(nose[0]), float(nose[1]))
                ) / shoulder_w

            d = min(d_l, d_r)

            now = time.time()

            # ==========================
            # 遲滯判斷：靠近 / 離開 / 維持
            # ==========================
            prev = state.get(pid, "far")

            if d < ENTER_T:
                is_near = True
            elif d > EXIT_T:
                is_near = False
            else:
                is_near = (prev == "near")  # 模糊地帶維持原狀態

            # ==========================
            # 狀態機：計數 puff
            # ==========================
            if prev == "far":
                if is_near:
                    state[pid] = "near"
                    near_frames[pid] = 1
                    far_frames[pid] = 0

            else:  # prev == "near"
                if is_near:
                    near_frames[pid] = near_frames.get(pid, 0) + 1
                    far_frames[pid] = 0

                else:
                    far_frames[pid] = far_frames.get(pid, 0) + 1

                    if far_frames[pid] >= GAP_MIN_FRAMES:
                        # 手真的放下了 → 檢查這次靠近的長度
                        nf = near_frames.get(pid, 0)

                        if PUFF_MIN_FRAMES <= nf <= PUFF_MAX_FRAMES:
                            puff_times.setdefault(pid, []).append(now)

                        state[pid] = "far"
                        near_frames[pid] = 0

            # 移除時間窗外的舊 puff
            if pid in puff_times:
                puff_times[pid] = [
                    t for t in puff_times[pid]
                    if now - t < PUFF_WINDOW
                ]

            n_puffs = len(puff_times.get(pid, []))
            x1, y1, x2, y2 = [int(v) for v in box]

            # ==========================
            # 判定與顯示
            # ==========================
            if n_puffs >= PUFF_COUNT:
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

                if now - last_evidence.get(pid, 0) > COOLDOWN_SEC:
                    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

                    cv2.imwrite(
                        "evidence_%s_id%d.jpg" % (ts, pid),
                        annotated
                    )

                    last_evidence[pid] = now

                    print(
                        "ALERT! Evidence saved:", ts,
                        "person id:", pid
                    )

            else:
                nf = near_frames.get(pid, 0)

                cv2.putText(
                    annotated,
                    "d=%.2f near=%d puffs=%d/%d"
                    % (d, nf, n_puffs, PUFF_COUNT),
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    if out is not None:
        out.write(annotated)

    cv2.imshow("Smoking Detection - press Q to quit", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame_count += 1

    if frame_count % 30 == 0:
        print("FPS: %.1f" % (frame_count / (time.time() - t0)))

cap.release()

if out is not None:
    out.release()

cv2.destroyAllWindows()

if out_name is not None:
    print("Done! Output saved to", out_name)
else:
    print("Done! (camera mode)")
