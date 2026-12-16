
import cv2
import sys
from ultralytics import YOLO


# ==========================
# 選擇影片來源
# ==========================

source = sys.argv[1] if len(sys.argv) > 1 else 0

if source == "0":
    source = 0


# ==========================
# 載入 YOLO 模型
# ==========================

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(source)

if not cap.isOpened():
    print("ERROR: cannot open:", source)
    sys.exit()


# 統計整部影片看到的類別
seen = {}


# ==========================
# 開始物件偵測
# ==========================

while cap.isOpened():

    ret, frame = cap.read()

    if not ret:
        break

    # conf 降到 0.1，顯示更多偵測結果
    results = model(frame, conf=0.1, verbose=False)

    r = results[0]

    # 直接畫出所有偵測結果
    annotated = r.plot()

    # ==========================
    # 統計偵測到的物件
    # ==========================

    for box in r.boxes:

        cls = int(box.cls[0])
        name = model.names[cls]
        conf = float(box.conf[0])

        # 記錄每個類別最高的信心值
        if name not in seen or conf > seen[name]:
            seen[name] = conf

    # ==========================
    # 顯示辨識結果
    # ==========================

    cv2.imshow(
        "DEBUG - press Q to quit",
        annotated
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================
# 釋放資源
# ==========================

cap.release()
cv2.destroyAllWindows()


# ==========================
# 輸出統計結果
# ==========================

print("=" * 40)
print("Classes detected in this video (best confidence):")

for name, conf in sorted(
    seen.items(),
    key=lambda x: -x[1]
):
    print(" %-15s %.2f" % (name, conf))
