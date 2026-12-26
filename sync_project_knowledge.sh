#!/usr/bin/env bash
# Author: Dr. Liu
# 用途: 將 AiStation Local Pro 專案規格與 README.md 同步至 knowledge/ 並重建記憶索引

set -euo pipefail

PROJECT_DIR="/home/dmliu/visual_record"
KB_DIR="${PROJECT_DIR}/knowledge"

cd "${PROJECT_DIR}"
mkdir -p "${KB_DIR}"

echo "📝 [1/3] 寫入 AiStation Local Pro 專案核心知識檔..."
cat <<'MD' > "${KB_DIR}/aistation_project_guide.md"
AiStation Local Pro 是劉老師在樹莓派 5B 8GB 上建置的地端智慧語音與視覺工作站，主程式為 ollama_ai.py，專案路徑位於 /home/dmliu/visual_record，使用 Python 3.13 與 uv 管理環境。

地端語言模型預設使用 Ollama 的 qwen2.5:3b，配置 4 執行緒、上下文視窗 1024、keep_alive 設為 -1 常駐記憶體，並開啟無縫整段播報模式，單次回覆精煉在 85 字以內。

語音架構採用 sherpa-onnx 本地喚醒詞偵測老法師與賈維斯，延遲低於 100 毫秒；離線辨識使用 SenseVoice int8 模型，搭配 WebRTC VAD 模式 2 過濾環境雜音，並以 OpenCC s2twp 轉成臺灣繁體中文。

語音播報 TTS 連網時預設使用內嵌式 Edge-TTS 臺灣男聲 zh-TW-YunJheNeural（語速加 8%），逾時 2.5 秒自動降級為本機 Piper TTS，最後備援 espeak-ng。

螢幕與硬體腳位配置：ST7789 240x320 TFT 螢幕背光 BLK 接 GPIO 12，CS 接 GPIO 17，DC 接 GPIO 24，RES 接 GPIO 22，SPI 為 MOSI GPIO 10 與 SCLK GPIO 11。

狀態指示燈與音訊硬體：綠燈人臉解鎖接 GPIO 6，紅燈系統警告接 GPIO 26，藍燈 AI 語音接 GPIO 27，被動蜂鳴器接 GPIO 13；收音使用 I2S INMP441 麥克風，播音使用 USB DAC，鏡頭為 IMX708 廣角攝影機。

板載感測器與主機遙測：系統每 10 秒自動讀取樹莓派 CPU 溫度與負載、記憶體、硬碟空間、開機時間、區域 IP 以及 I2C 位址 0x38 的 AHT10 或 AHT20 室內溫濕度感測器，相關提問直接由本機資料回答不往外搜尋。

網路搜尋與智慧記憶規則：台北內湖天氣採本地 0 延遲直達，外地天氣、國道交通路況與時事人物自動走本機 Docker SearXNG 極速搜尋。智慧快取效期為股市 2 分鐘、路況 5 分鐘、新聞 15 分鐘、天氣 1 小時、一般知識 24 小時。

常用語音指令：喊老法師喚醒後可說「記住某某事」存入長期記憶、說「答錯了正確的是某某」寫入糾錯學習、說「更新知識庫」熱重載筆記、說「清除記憶」清空對話與暫存快取。

終端機快捷鍵：空白鍵播報系統狀態，V 鍵強制錄音 3.5 秒，C 鍵停止響鈴或從圖文資訊卡片提早返回主頁，加減號調整人臉門檻，左右中括號調整收音門檻，Q 鍵安全關機並釋放 GPIO。

Telegram 遠端管理指令：直接上傳 .md 或 .txt 檔可自動存入 knowledge 並重載；輸入 /kb 加文字可寫入筆記，/kb_list 查看知識庫清單，/kb_reload 手動重載，/agy 可遠端呼叫 Antigravity CLI。
MD

echo "🔄 [2/3] 檢查並同步根目錄 README.md（自動過濾程式碼區塊以利 3B 模型檢索）..."
uv run python - <<'PY'
import re
from pathlib import Path

root = Path("/home/dmliu/visual_record")
kb_dir = root / "knowledge"
candidates = [root / "README.md", root / "Ollama README.md"]
synced = 0

for src_file in candidates:
    if not src_file.exists():
        continue
    raw = src_file.read_text(encoding="utf-8", errors="ignore")
    # 移除 ```...``` 程式碼區塊與多餘 Markdown 符號，保留純文字資訊
    cleaned = re.sub(r"```.*?```", "", raw, flags=re.DOTALL)
    cleaned = re.sub(r"[#*`|]+", " ", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    out_name = "readme_synced.md" if src_file.name == "README.md" else "ollama_readme_synced.md"
    (kb_dir / out_name).write_text(cleaned + "\n", encoding="utf-8")
    print(f"   ✅ 已同步 {src_file.name} -> knowledge/{out_name}")
    synced += 1

if synced == 0:
    print("   ℹ️ 根目錄尚無 README.md，已略過同步（已由 aistation_project_guide.md 涵蓋核心規格）。")
PY

echo "📚 [3/3] 重建 SQLite 個人知識庫索引..."
uv run python memory_engine.py
echo "✅ 全部完成！您現在可以直接問老法師關於本專案的腳位、指令或架構。"
