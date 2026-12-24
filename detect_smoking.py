
import cv2
import math
import sys
import csv
import datetime
import threading
from line_notify import send_line_message
from pathlib import Path
from ultralytics import YOLO


# ==========================
# 可調參數
# ==========================
CLOSE_T = 0.9  # d 低於此值 = 手碰到嘴（dip 開始）
RELEASE_T = 1.4  # d 高於此值 = 手拿開
RELEASE_FRAMES = 3  # 連續高於 RELEASE_T 幾幀才算真的拿開
MIN_DIP_FRAMES = 2  # dip 至少持續幾幀（濾雜訊）
PUFF_COUNT = 3  # 窗口內幾次碰嘴 → 判定抽菸
WINDOW_SEC = 45  # 觀察窗口（秒，用幀數換算）
COOLDOWN_SEC = 30  # 存證冷卻
JUMP_RESET = 1.5  # ID 跳變重置

source = sys.argv[1] if len(sys.argv) > 1 else "0"

IS_CAMERA = source.isdigit()

if IS_CAMERA:
    source = int(source)

model = YOLO("yolo11n-pose.pt")
cap = cv2.VideoCapture(source)

if not cap.isOpened():
    print("ERROR: cannot open:", source)
    sys.exit()

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0 or IS_CAMERA:
    fps = 14.0  # 攝影機模式用實測 FPS

WINDOW_FRAMES = int(WINDOW_SEC * fps)
COOLDOWN_FRAMES = int(COOLDOWN_SEC * fps)

log = open("debug_log.csv", "w", newline="", encoding="utf-8")
logw = csv.writer(log)

logw.writerow(["frame", "pid", "d", "state", "n_puffs"])

dip_state = {}  # "idle" / "dipping" / "releasing"
dip_len = {}
release_len = {}
puff_frames = {}  # 每個 ID 的 puff 發生幀
last_evidence = {}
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

            if pid in last_center:
                if math.dist((cx, cy), last_center[pid]) > bw * JUMP_RESET:
                    puff_frames[pid] = []
                    dip_state[pid] = "idle"

            last_center[pid] = (cx, cy)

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

            # ==========================
            # dip 狀態機
            # ==========================
            st = dip_state.get(pid, "idle")

            if st == "idle":
                if d < CLOSE_T:
                    dip_state[pid] = "dipping"
                    dip_len[pid] = 1

            elif st == "dipping":
                if d < CLOSE_T:
                    dip_len[pid] = dip_len.get(pid, 0) + 1

                elif d > RELEASE_T:
                    dip_state[pid] = "releasing"
                    release_len[pid] = 1

                # 0.9~1.4 之間：維持 dipping（遲滯）

            elif st == "releasing":
                if d > RELEASE_T:
                    release_len[pid] = release_len.get(pid, 0) + 1

                    if release_len[pid] >= RELEASE_FRAMES:
                        # dip 完成！
                        if dip_len.get(pid, 0) >= MIN_DIP_FRAMES:
                            puff_frames.setdefault(pid, []).append(frame_idx)

                        dip_state[pid] = "idle"
                        dip_len[pid] = 0

                elif d < CLOSE_T:
                    dip_state[pid] = "dipping"  # 又碰回去，同一次 dip
                    dip_len[pid] = dip_len.get(pid, 0) + 1

            # 移除窗口外的 puff（幀數計時）
            if pid in puff_frames:
                puff_frames[pid] = [
                    f for f in puff_frames[pid]
                    if frame_idx - f < WINDOW_FRAMES
                ]

            n_puffs = len(puff_frames.get(pid, []))

            logw.writerow([
                frame_idx,
                pid,
                round(d, 2),
                dip_state.get(pid, "idle"),
                n_puffs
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

                if frame_idx - last_evidence.get(pid, -99999) > COOLDOWN_FRAMES:
                    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

                    cv2.imwrite(
                        "evidence_%s_id%d.jpg" % (ts, pid),
                        annotated
                    )

                    last_evidence[pid] = frame_idx
                    print("ALERT! Evidence saved:", ts, "id:", pid)

                    # ===== 發送 LINE 通知給教官 =====
                    msg = (
                        "【抽菸警報】\n"
                        "地點：樓梯間\n"
                        "時間：%s\n"
                        "人員編號：ID %d\n"
                        "已自動存證，請前往查看。"
                        % (
                            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            pid
                        )
                    )

                    threading.Thread(
                        target=send_line_message,
                        args=(msg,),
                        daemon=True
                    ).start()

            else:
                cv2.putText(
                    annotated,
                    "id%d d=%.2f puffs=%d/%d"
                    % (pid, d, n_puffs, PUFF_COUNT),
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

    cv2.imshow("Smoking Detection - press Q to quit", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

    frame_idx += 1

cap.release()
cv2.destroyAllWindows()
log.close()

print("Done!")
