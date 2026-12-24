
import cv2
import math
import sys
import csv
import time
from pathlib import Path
from ultralytics import YOLO

ENTER_T = 1.5
EXIT_T = 2.0
PUFF_MIN_FRAMES = 7
PUFF_MAX_FRAMES = 70
GAP_MIN_FRAMES = 7
PUFF_WINDOW = 45
PUFF_COUNT = 2
JUMP_RESET = 1.5  # 框中心移動超過自身寬度 1.5 倍 → 視為 ID 跳變，重置

source = sys.argv[1] if len(sys.argv) > 1 else "0"

IS_CAMERA = source.isdigit()

if IS_CAMERA:
    source = int(source)

model = YOLO("yolo11n-pose.pt")
cap = cv2.VideoCapture(source)

if not cap.isOpened():
    print("ERROR: cannot open:", source)
    sys.exit()

log = open("debug_log.csv", "w", newline="", encoding="utf-8")
logw = csv.writer(log)

logw.writerow([
    "frame", "pid", "d", "nose_conf", "lw_conf", "rw_conf",
    "shoulder_w", "n_puffs", "skipped"
])

state = {}
near_frames = {}
far_frames = {}
puff_times = {}
last_center = {}

frame_idx = 0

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

            x1, y1, x2, y2 = [int(v) for v in box]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            bw = max(x2 - x1, 1)

            # ID 跳變偵測：同一 ID 的框瞬間移動太遠 → 重置紀錄
            if pid in last_center:
                jump = math.dist((cx, cy), last_center[pid])

                if jump > bw * JUMP_RESET:
                    puff_times[pid] = []
                    state[pid] = "far"
                    near_frames[pid] = 0

            last_center[pid] = (cx, cy)

            shoulder_w = math.dist(
                (float(l_sh[0]), float(l_sh[1])),
                (float(r_sh[0]), float(r_sh[1]))
            )

            nc = float(nose[2])
            lc = float(l_wrist[2])
            rc = float(r_wrist[2])

            if shoulder_w < 1 or nc < 0.5:
                # 被跳過的人也要記錄+顯示，才能抓到「漏偵測」
                logw.writerow([
                    frame_idx, pid, "", round(nc, 2),
                    round(lc, 2), round(rc, 2),
                    round(shoulder_w, 1), 0, "SKIP"
                ])

                cv2.putText(
                    annotated,
                    "id%d SKIP nose=%.2f sw=%.0f" % (pid, nc, shoulder_w),
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2
                )

                continue

            d_l = 999.0
            d_r = 999.0

            if lc > 0.5:
                d_l = math.dist(
                    (float(l_wrist[0]), float(l_wrist[1])),
                    (float(nose[0]), float(nose[1]))
                ) / shoulder_w

            if rc > 0.5:
                d_r = math.dist(
                    (float(r_wrist[0]), float(r_wrist[1])),
                    (float(nose[0]), float(nose[1]))
                ) / shoulder_w

            d = min(d_l, d_r)

            now = time.time()
            prev = state.get(pid, "far")

            if d < ENTER_T:
                is_near = True
            elif d > EXIT_T:
                is_near = False
            else:
                is_near = (prev == "near")

            if prev == "far":
                if is_near:
                    state[pid] = "near"
                    near_frames[pid] = 1
                    far_frames[pid] = 0

            else:
                if is_near:
                    near_frames[pid] = near_frames.get(pid, 0) + 1
                    far_frames[pid] = 0

                else:
                    far_frames[pid] = far_frames.get(pid, 0) + 1

                    if far_frames[pid] >= GAP_MIN_FRAMES:
                        nf = near_frames.get(pid, 0)

                        if PUFF_MIN_FRAMES <= nf <= PUFF_MAX_FRAMES:
                            puff_times.setdefault(pid, []).append(now)

                        state[pid] = "far"
                        near_frames[pid] = 0

            if pid in puff_times:
                puff_times[pid] = [
                    t for t in puff_times[pid]
                    if now - t < PUFF_WINDOW
                ]

            n_puffs = len(puff_times.get(pid, []))

            logw.writerow([
                frame_idx, pid, round(d, 2), round(nc, 2),
                round(lc, 2), round(rc, 2),
                round(shoulder_w, 1), n_puffs, ""
            ])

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
                    "id%d SMOKING!" % pid,
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 0, 255),
                    2
                )

            else:
                cv2.putText(
                    annotated,
                    "id%d d=%.2f p=%d" % (pid, d, n_puffs),
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    cv2.imshow("DEBUG - press Q to quit", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()
log.close()

print("Done! Log saved to debug_log.csv")
