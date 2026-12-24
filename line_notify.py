
import requests
from line_config import CHANNEL_ACCESS_TOKEN

API_URL = "https://api.line.me/v2/bot/message/broadcast"


def send_line_message(text):
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + CHANNEL_ACCESS_TOKEN,
    }

    payload = {
        "messages": [
            {"type": "text", "text": text}
        ]
    }

    try:
        r = requests.post(
            API_URL,
            headers=headers,
            json=payload,
            timeout=10
        )

        if r.status_code == 200:
            print("LINE message sent!")
        else:
            print("LINE send failed:", r.status_code, r.text)

    except Exception as e:
        print("LINE send error:", e)


if __name__ == "__main__":
    # 直接執行此檔 = 發送測試訊息
    send_line_message("測試訊息：抽菸偵測系統連線成功！")
