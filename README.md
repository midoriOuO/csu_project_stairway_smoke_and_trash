樓梯間抽菸與垃圾偵測系統

使用 YOLO11-Pose 偵測樓梯間抽菸行為，並規劃垃圾偵測功能。

環境安裝

1. 安裝 Python 3.13
2. 安裝套件：

pip install -r requirements.txt

3. 影片檔請放入 videos/smoking 與 videos/normal 資料夾（不含在本倉庫中）
4. 需自行建立 line_config.py 並填入 CHANNEL_ACCESS_TOKEN

使用方式

- 萃取關鍵點：python extract_keypoints.py
- 數據分析：python analyze.py / python analyze2.py
- 抽菸偵測：python detect_smoking.py videos/smoking/smoke_01.mp4
- 垃圾偵測（開發中）：python detect_trash.py

判斷邏輯

- 特徵：手腕到鼻子距離 / 肩寬 < 1.5
- 警報：分數累積 45 幀（約 1.5 秒）
