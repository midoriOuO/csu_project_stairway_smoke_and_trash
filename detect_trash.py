
import cv2
import sys
from ultralytics import YOLO


# ==========================
# 可調參數
# ==========================

TRASH_CLASSES = {
    39: "bottle",
    41: "cup",
    26: "handbag",
    73: "book"
}

GROUND_RATIO = 0.55   # 物體中心在畫面下方 55% 以下視為「地面區域」
ALARM_FRAMES = 30     # 連續偵測約 1 秒才判定（過濾閃爍誤判）
CONF = 0.35           # 物件偵測信心值


# ==========================
# 選擇影片來源
# ==========================

source = sys.argv[1] if len(sys.argv) > 1 else 0

if source == "0":
    source = 0


# ==========================
# 載入 YOLO 模型
# ==========================

model = YOLO("yolo11n.pt")  # 物件偵測模型（第一次會自動下載）

cap = cv2.VideoCapture(source)

if not cap.isOpened():
    print("ERROR: cannot open:", source)
    sys.exit()


# ==========================
# 設定地面區域
# ==========================

h_frame = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
ground_y = int(h_frame * GROUND_RATIO)

# 垃圾累積分數
trash_score = 0


# ==========================
# 開始物件偵測
# ==========================

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    # YOLO 物件偵測
    results = model(frame, conf=CONF, verbose=False)

    r = results[0]
    annotated = frame.copy()

    # 畫出地面分界線（除錯用）
    cv2.line(
        annotated,
        (0, ground_y),
        (annotated.shape[1], ground_y),
        (255, 200, 0),
        1
    )

    found_trash = False

    # ==========================
    # 逐一檢查偵測到的物件
    # ==========================

    for box in r.boxes:

        cls = int(box.cls[0])

        # 確認是否為指定物件
        if cls not in TRASH_CLASSES:
            continue

        # 取得物件框座標
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]

        # 計算物體中心點
        cy = (y1 + y2) // 2

        # 判斷物體是否位於地面區域
        if cy > ground_y:

            found_trash = True

            # 畫出物件框
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 165, 255),
                2
            )

            # 顯示物件名稱
            cv2.putText(
                annotated,
                TRASH_CLASSES[cls],
                (x1, y1 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 165, 255),
                2
            )

    # ==========================
    # 累積 / 衰減分數
    # ==========================

    if found_trash:
        trash_score = min(
            trash_score + 1,
            ALARM_FRAMES
        )
    else:
        trash_score = max(
            trash_score - 1,
            0
        )

    # ==========================
    # 垃圾落地警示
    # ==========================

    if trash_score >= ALARM_FRAMES:

        cv2.putText(
            annotated,
            "TRASH ON GROUND!",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 255),
            3
        )

    # ==========================
    # 顯示辨識結果
    # ==========================

    cv2.imshow(
        "Trash Detection - press Q to quit",
        annotated
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================
# 釋放資源
# ==========================

cap.release()
cv2.destroyAllWindows()

print("Detection finished!")