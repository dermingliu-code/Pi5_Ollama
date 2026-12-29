# AiStation Local Pro (`Pi5_Ollama`)

> **基於 Raspberry Pi 5B (8GB) + Ollama (`qwen2.5:3b`) 的低延遲邊緣 AI 語音與視覺工作站**  
> **Author:** Dr. Liu ｜ **Target Repo:** [`dermingliu-code/Pi5_Ollama`](https://github.com/dermingliu-code/Pi5_Ollama) ｜ **Runtime:** Python 3.13 + `uv` (ARM64)

**AiStation Local Pro** 是一套專為 Raspberry Pi 5B 打造的邊緣智慧語音助理系統。系統整合了 **YuNet / SFace 人臉辨識解鎖**、**sherpa-onnx 本地喚醒詞（「老法師」）與語音打斷（Barge-in）**、**臺灣清晰明亮女聲串流 TTS 管線**、**雙軌即時聯網檢索與 3B 事實覆寫**、**SQLite 個人長期記憶與知識庫 RAG**、**ST7789 動態圖文簡報卡片**，以及 **Telegram 雙向遠端面板與 Antigravity CLI (`/agy`) 安全橋接**，在樹莓派單板電腦上實現流暢、低延遲且具備離線容錯能力的全天候 AI 互動體驗。

---

## 核心亮點

### 1. 臺灣清晰明亮女聲串流管線 (`tts_engine.py`)
- **常駐事件迴圈 + 內嵌式 `edge-tts`**：預設使用 `zh-TW-HsiaoChenNeural`（語速 `+6%`、音高 `+2Hz`），背景維護單一常駐 `asyncio` 事件迴圈，消除每次語音合成重建迴圈與啟動 CLI 子程序的延遲。
- **`miniaudio` 記憶體極速解碼**：於 RAM 中以約 3ms 將 MP3 直接解碼為 48kHz `float32` PCM（無 `miniaudio` 時自動降級 `ffmpeg`）。
- **400ms USB DAC 喚醒緩衝**：透過 `TTS_DAC_WAKE_PAD_SEC=0.40` 自動前置靜音填充，徹底解決 USB DAC 休眠喚醒時首字被吞字的問題。
- **智慧切句與首句搶先播報**：`split_sentences()` 會先執行口語正規化（轉換 `°C`、`%`、`PM2.5`、`17:30` 等符號），長首句依逗號提前切分並搭配雙執行緒預抓佇列（`queue.Queue`），大幅壓低首字播報延遲（TTFA < 1s）；斷網時自動三級降級至 **Piper TTS** → **`espeak-ng`**。

### 2. 雙軌即時聯網檢索與 3B 事實覆寫 (`fast_apis.py` + `web_tools.py`)
- **快軌結構化 API (`fast_apis.py`，~200–300ms 繞過 LLM)**：
  - **台美股即時報價**：直連 Yahoo Finance Chart JSON（支援大盤、台積電、鴻海、聯發科、輝達、蘋果與 4 碼台股代號）。
  - **台灣即時新聞頭條**：直讀 Google News 繁中 RSS。
  - **全球氣象與未來 7 天預報**：Open-Meteo Geocoding + Forecast API，內建常用城市座標表與一週趨勢彙整。
- **深軌本機 SearXNG 檢索 (`web_tools.py` + `ollama_ai.py`)**：
  - 鎖定高穩定引擎（`SEARXNG_ENGINES="google cse,brave"`）、屏蔽內容農場網域、標題去重並精準控制在 **430 字高密度摘要預算**內，專為 3B 小模型最佳化。
  - **年份自動補全**：對含「現任 / 上一任 / 前任 / 最新 / 今年」等時間相對詞的查詢自動補上當年年份。
  - **3B 事實覆寫注入**：將今日日期與最新搜尋結果直接封裝進最後一則 `user` message（`_inject_web_results_into_user_msg`），避免 `qwen2.5:3b` 忽略尾端系統提示而固守過期訓練記憶。
  - **智慧時效快取（Smart TTL Cache）**：股市 2 分鐘、路況 5 分鐘、新聞 15 分鐘、氣象 1 小時、一般知識 24 小時，主機與室內感測器數值採即時不快取且阻斷外搜。

### 3. 本地 KWS 喚醒、語音打斷與 ST7789 動態介面 (`sherpa_voice.py` + `emotion_display.py` + `ollama_ai.py`)
- **本地秒速喚醒與離線辨識**：以 `sherpa-onnx` Zipformer KWS 常駐偵測「老法師 / 賈維斯」，搭配 **WebRTC VAD（模式 2）** 抗環境雜音與 **SenseVoice int8 / faster-whisper** 離線 STT 備援，並透過 **OpenCC (`s2twp`)** 自動轉為臺灣繁體慣用語。
- **語音打斷（Barge-in）**：播報長回覆途中可透過喚醒詞即時觸發 `_tts_abort_event` 中斷目前音訊輸出。
- **ST7789 2x 超取樣向量情緒與生命感動畫（7 種情緒表情取代文字卡片、人臉喚醒 WELCOME 動畫、休眠前 2 秒 SLEEPY 打哈欠閉眼動畫）**：透過 `emotion_display.py` 以 2x 超取樣反鋸齒即時繪製霓虹動態表情；命中情緒關鍵詞時自動以 7 種情緒表情（`HAPPY`、`SHY`、`LOVE`、`SORRY`、`ANGRY`、`PROUD`、`SURPRISED`）取代文字卡片，人臉解鎖時播放三階段睜眼微笑 `WELCOME` 喚醒動畫，閒置準備關屏前播放 2 秒 `SLEEPY` 打哈欠閉眼漸暗動畫（期間偵測到互動可即時中止休眠）。
- **ST7789 240×320 多模式動態卡片**：支援 `DASHBOARD`（人臉狀態、內湖氣象/MOENV 空品、即時收音 16 段頻譜）、`INFO_CARD`（自動分類氣象/路況/財經/系統/AI 主題色與向量圖示、自動換行與倒數返回進度條）、`EMOTION`（2x 超取樣向量情緒與喚醒/休眠動畫）、`RADAR`（64 射線極座標語音雷達）與 `SPIDER`（待機警戒動畫）。
- **人臉解鎖與晨間主動簡報**：YuNet + SFace 4 幀投票解鎖，於每日 `06:00–11:00` 首次入座時自動語音播報日期、星期、AHT10/AHT20 室內溫濕度（若已接 I2C `0x38`）、內湖天氣與空品狀態，並內建 60 分鐘番茄鐘久坐提醒。

### 4. 個人長期記憶、Telegram 雙向控制與 `/agy` 安全橋接 (`memory_engine.py` + `ollama_ai.py`)
- **SQLite 輕量學習引擎 (`memory_engine.py`)**：支援語音指令「記住…」寫入長期記憶、「答錯了，正確的是…」建立糾錯優先覆寫、以及 `knowledge/*.md` 段落切片 RAG 檢索。
- **Telegram 動態面板與知識庫熱重載**：嚴格 `TELEGRAM_ALLOWED_CHAT_ID` 白名單認證，支援系統狀態、現場拍照推播、60/40 最愛洗牌音樂面板、鬧鐘/計時面板；可直接上傳 `.md` / `.txt` 檔或輸入 `/kb`、`/kb_list`、`/kb_reload` 即時入庫並重建索引。
- **Antigravity CLI (`/agy`) 安全橋接**：支援 `/agy <任務>`、`/agy_status`、`/agy_stop`；強制 `shell=False`、正則攔截高風險指令、子程序剝離 Telegram 金鑰環境變數、獨立 Process Group 逾時強殺與長文自動分段回傳。

---

## 系統架構圖

```mermaid
flowchart TD
    subgraph Input["多模態感測與輸入層"]
        MIC["INMP441 I2S 麥克風 (48kHz)"]
        CAM["IMX500 相機 (YuNet + SFace 人臉解鎖)"]
        I2C["I2C 0x38 感測器 (AHT10/AHT20) & 主機遙測"]
        TG_IN["Telegram 面板 / /kb 知識庫 / /agy CLI"]
    end

    subgraph VoiceFront["本地語音前端"]
        KWS["sherpa_voice.py (Zipformer KWS '老法師' & Barge-in)"]
        VAD["WebRTC VAD (模式 2) + 黃金節奏收音"]
        STT["雙軌 STT: Google zh-TW -> SenseVoice / Whisper + OpenCC"]
    end

    subgraph Core["ollama_ai.py 核心路由與大腦"]
        LOCAL["L0 本地直達指令 (音樂/鬧鐘/計時/音量/拍照/內湖天氣/MOENV空品)"]
        MEM["memory_engine.py (糾錯覆寫 -> 長期記憶 & knowledge/ RAG)"]
        CACHE["Smart TTL Cache (股市2m / 路況5m / 新聞15m / 氣象1h)"]
        FAST["fast_apis.py (200ms 財經/新聞RSS/全球與一週氣象)"]
        SEARX["web_tools.py (本機 SearXNG 引擎篩選 + 年份補全 + 430字摘要)"]
        LLM["地端 Ollama (qwen2.5:3b, keep_alive=-1, 3B 事實覆寫)"]
        AGY["Antigravity CLI 安全橋接 (無 shell=True / 去敏環境變數)"]
    end

    subgraph Output["語音與視覺輸出層"]
        TTS["tts_engine.py (Edge-TTS zh-TW-HsiaoChenNeural + miniaudio 3ms解碼 + 400ms DAC 緩衝)"]
        FALLBACK_TTS["離線降級: Piper TTS -> espeak-ng"]
        DAC["USB DAC 連續混音引擎 (TTS Ducking + 60/40 音樂串流)"]
        TFT["ST7789 240x320 TFT (DASHBOARD / INFO_CARD / EMOTION / RADAR / SPIDER)"]
        HW["GPIO LED (D6/D26/D27) + 被動蜂鳴器 (D13)"]
    end

    MIC --> KWS
    MIC --> VAD --> STT --> LOCAL
    KWS -->|秒速喚醒 / 打斷播報| LOCAL
    CAM -->|人臉授權 & 晨間簡報| Core
    I2C -->|每10秒注入 System Prompt| LLM
    TG_IN --> LOCAL
    TG_IN --> MEM
    TG_IN --> AGY

    LOCAL -->|未命中本地指令| MEM
    MEM -->|無糾錯覆寫| CACHE
    CACHE -->|未命中快取| FAST
    FAST -->|開放知識/時事查證| SEARX --> LLM
    FAST -->|結構化秒答| TTS
    MEM -->|注入個人記憶/知識切片| LLM
    LLM --> TTS
    TTS -->|斷網自動降級| FALLBACK_TTS --> DAC
    TTS --> DAC
    Core --> TFT
    Core --> HW
```

---

## 檔案結構與模組說明表

下表完整列出本次同步至 GitHub 倉庫的**全部 19 個專案檔案**與其職責（所有金鑰 `.env`、個人隱私筆記、二進位模型、日誌與音訊檔均透過白名單制 `.gitignore` 嚴格排除）：

| 檔案路徑 | 類別 | 職責與功能說明 |
| :--- | :--- | :--- |
| `ollama_ai.py` | 核心主程式 | AiStation Local Pro 主控引擎：整合人臉解鎖、WebRTC VAD 收音、本地指令路由、Smart TTL 快取、Ollama 推理與 3B 事實覆寫、ST7789 多模式渲染與情緒/喚醒/休眠過場排程、60/40 音樂混音、晨間簡報、Telegram 面板與 `/agy` 安全橋接 |
| `emotion_display.py` | 核心模組 | ST7789 2x 超取樣反鋸齒向量情緒與生命感動畫引擎：零延遲情緒關鍵詞偵測與 7 種情緒表情（`HAPPY`/`SHY`/`LOVE`/`SORRY`/`ANGRY`/`PROUD`/`SURPRISED`）取代文字卡片、人臉喚醒 `WELCOME` 三階段動畫，以及休眠前 2 秒 `SLEEPY` 打哈欠閉眼過場動畫 |
| `tts_engine.py` | 核心模組 | 極速串流 TTS 引擎：常駐 `asyncio` 迴圈驅動 `edge-tts` (`zh-TW-HsiaoChenNeural`)、口語正規化、首句搶先切句、`miniaudio` RAM 解碼與 400ms USB DAC 喚醒靜音填充 |
| `fast_apis.py` | 核心模組 | 200–300ms 輕量結構化即時 API：Yahoo Finance 台美股報價、Google News 台灣繁中 RSS、Open-Meteo 全球即時氣象與未來 7 天預報 |
| `web_tools.py` | 核心模組 | 進階聯網與 Ollama Tool Calling 工具組：`yfinance` 雙層股價、中央社 RSS、Jina Reader / BeautifulSoup 網頁正文爬蟲，以及本機 SearXNG 高穩定引擎篩選與 430 字摘要器 |
| `memory_engine.py` | 核心模組 | SQLite 輕量級個人記憶與 RAG 引擎：管理長期記憶 (`memories`)、語音糾錯覆寫 (`corrections`) 與 `knowledge/` 文件段落切片索引 (`knowledge_chunks`) |
| `sherpa_voice.py` | 核心模組 | `sherpa-onnx` 本地語音模組：Zipformer 低延遲喚醒詞偵測（KWS「老法師 / 賈維斯」）與 SenseVoice `int8` 離線語音辨識 |
| `tests/test_ollama_ai.py` | 單元測試 | 23 項全離線 Mock 單元回歸測試：涵蓋音樂/音量/鬧鐘/計時、AGY 控制、MOENV 與備援、WebRTC VAD、Sherpa KWS/SenseVoice、INFO_CARD、Smart TTL Cache、主機遙測、`memory_engine` RAG，以及情緒表情、`WELCOME` 喚醒與 `SLEEPY` 休眠過場動畫 |
| `tests/e2e_web_verify.py` | 端對端驗證 | 真實聯網查證 E2E 腳本：Spy 驗證本機 SearXNG 確實觸發，並檢驗 `qwen2.5:3b` 能正確覆寫時事事實（如現任與上一任美國總統） |
| `sync_project_knowledge.sh` | 輔助腳本 | 自動將專案核心規格與 `README.md` 清洗同步至 `knowledge/` 並重建 SQLite 知識庫索引 |
| `knowledge/aistation_project_guide.md` | 知識庫範本 | 系統架構、硬體腳位、語音指令與快捷鍵之純文字知識範本（供老法師自我檢索回答，無個資/金鑰） |
| `knowledge/hardware_notes.md` | 知識庫範本 | ST7789 螢幕、狀態 LED 與蜂鳴器 BCM 腳位對照範本（無個資/金鑰） |
| `pyproject.toml` | 環境設定 | Python 3.13 專案中繼資料、核心硬體套件相依清單與 `pytest` 設定 |
| `uv.lock` | 環境鎖定 | `uv` 精準相依版本鎖定檔，確保樹莓派跨環境可重現建置 |
| `.python-version` | 環境設定 | 指定 `uv` 專案預設 Python 版本（`3.13`） |
| `.env.example` | 設定範本 | 依實機 `.env` 鍵名產生的無金鑰環境變數範本，含完整分類註解與安全佔位符 |
| `.gitignore` | 安全規則 | 嚴格白名單制（首行 `*`）忽略規則，僅放行已審核程式碼與文件並強制排除 `.env`、`*.pyc` 與大檔案 |
| `README.md` | 專案文件 | 專案完整架構說明、硬體腳位表、快速部署指南、`systemd` 服務設定與測試驗證指令 |
| `AGY_GIT_DEPLOY.md` | 部署規範 | 本專案 Git 淨化部署工作流與安全護欄規格書 |

---

## 硬體接線配置 (Raspberry Pi 5B BCM 腳位)

| 硬體模組 | 規格 / 介面 | BCM 腳位配置 |
| :--- | :--- | :--- |
| **ST7789 TFT 螢幕** | 240×320, SPI 24MHz, 旋轉 180° | `BLK=D12`, `CS=D17`, `DC=D24`, `RES=D22`, `SDA=D10 (MOSI)`, `SCL=D11 (SCLK)` |
| **狀態指示 LED** | 數位輸出 (`digitalio`) | `綠燈(人臉解鎖)=D6`, `紅燈(系統/警告)=D26`, `藍燈(AI/語音)=D27` |
| **被動蜂鳴器** | PWM 輸出 (`pwmio`) | `PWM=D13`（支援 `BUZZER_UI_BEEP=false` 靜音日常嗶聲，保留鬧鐘/計時響鈴） |
| **麥克風輸入** | I2S INMP441 | 48kHz, 單聲道, `blocksize=2048`（自動配對 `voicehat` / `snd_rpi`） |
| **喇叭輸出** | USB DAC | 48kHz, 立體聲, 連續混音引擎 + 靜音微擾動防休眠 |
| **視覺攝影機** | IMX500 (`Picamera2`) | 640×480 旋轉 180°, YuNet + SFace 人臉解鎖 |
| **室內溫濕度（選配）** | I2C Bus 1 (`smbus2`) | AHT10 / AHT20 位址 `0x38`（未接硬體時靜默略過） |

---

## 快速部署與執行指南

### 1. 取得專案並安裝 `uv` 環境

```bash
git clone git@github.com:dermingliu-code/Pi5_Ollama.git
cd Pi5_Ollama

# 同步基礎相依套件（Python 3.13）
uv sync

# 安裝語音串流、離線辨識、繁體轉換與聯網工具擴充套件
uv pip install edge-tts miniaudio opencc-python-reimplemented \
  webrtcvad-wheels SpeechRecognition faster-whisper sherpa-onnx \
  piper-tts yfinance feedparser beautifulsoup4 python-dotenv requests smbus2
```

### 2. 準備地端 Ollama 模型與本機 SearXNG

```bash
# 拉取並預熱預設 3B 模型
ollama pull qwen2.5:3b

# （選配）啟動本機 Docker SearXNG 供開放式時事聯網查證
mkdir -p ~/searxng
docker run -d --name searxng --restart unless-stopped \
  -p 127.0.0.1:8080:8080 \
  -v ~/searxng:/etc/searxng \
  searxng/searxng:latest
# 請於 ~/searxng/settings.yml 的 search.formats 啟用 json 格式後重啟容器
```

### 3. 設定環境變數 (`.env.example` → `.env`)

```bash
cp .env.example .env
nano .env
```

重點設定項目說明：

| 環境變數 | 建議值 | 說明 |
| :--- | :--- | :--- |
| `TELEGRAM_BOT_TOKEN` / `TELEGRAM_ALLOWED_CHAT_ID` | *(自行填入)* | Telegram Bot Token 與授權 Chat ID 白名單（切勿提交至 Git） |
| `OLLAMA_MODEL` / `OLLAMA_KEEP_ALIVE` | `qwen2.5:3b` / `-1` | 地端模型與常駐記憶體設定，消除冷啟動延遲 |
| `EDGE_TTS_VOICE` / `EDGE_TTS_RATE` / `EDGE_TTS_PITCH` | `zh-TW-HsiaoChenNeural` / `+6%` / `+2Hz` | 臺灣清晰明亮女聲設定（男聲可改 `zh-TW-YunJheNeural`） |
| `TTS_DAC_WAKE_PAD_SEC` | `0.40` | USB DAC 喚醒前置靜音秒數，避免開頭吞字 |
| `STT_ENGINE` / `USE_SHERPA_KWS` | `auto` / `true` | `auto` 優先 Google STT、斷網自動切換 SenseVoice/Whisper；啟用本地喚醒詞 |
| `SEARXNG_URL` / `SEARXNG_ENGINES` | `http://127.0.0.1:8080/search` / `google cse,brave` | 本機 SearXNG 端點與高穩定搜尋引擎清單 |
| `MOENV_API_KEY` | *(選填)* | 環境部即時空品金鑰；留空或連線異常時自動備援 Open-Meteo |
| `AGY_ENABLED` / `AGY_TIMEOUT_SEC` | `true` / `120` | Telegram `/agy` Antigravity CLI 安全橋接開關與逾時秒數 |

> 若需同步專案知識庫至 SQLite RAG 索引，可執行：
> ```bash
> bash sync_project_knowledge.sh
> ```

### 4. 前景互動執行 (`tmux`)

```bash
tmux new -s ollama_ai 'uv run python ollama_ai.py'
```

終端機快捷鍵：`[空白]` 系統簡報 ｜ `[V]` 強制錄音 3.5s ｜ `[C/S]` 停止響鈴或提早關閉卡片 ｜ `[+ / -]` 微調人臉門檻 ｜ `[ / ]` 微調收音門檻 ｜ `[Q]` 安全關機並釋放 GPIO。

### 5. `systemd` 24/7 背景守護服務設定

建立使用者層級守護服務 `~/.config/systemd/user/aistation.service`：

```ini
[Unit]
Description=AiStation Local Pro (Raspberry Pi 5B Edge AI Voice Assistant)
After=network-online.target sound.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=/home/dmliu/visual_record
ExecStart=/home/dmliu/.local/bin/uv run python ollama_ai.py
Restart=on-failure
RestartSec=5
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=default.target
```

啟用開機自啟與 24/7 常駐運行：

```bash
# 允許使用者於未登入狀態持續運行背景服務
sudo loginctl enable-linger $USER

# 重載並啟動服務
systemctl --user daemon-reload
systemctl --user enable --now aistation.service

# 檢視服務狀態與即時日誌
systemctl --user status aistation.service
journalctl --user -u aistation.service -f
```

---

## 驗證與測試指令

### 1. 離線單元回歸測試（23 項 `unittest`）
完全 Mock 硬體腳位（GPIO / SPI / Camera / Audio）與外部網路，可在無硬體鎖定狀態下快速驗證全模組邏輯：

```bash
uv run python -m unittest tests/test_ollama_ai.py -v
```

### 2. 真實聯網查證端對端測試 (`e2e_web_verify.py`)
需先確認本機 **Ollama (`127.0.0.1:11434`)** 與 **SearXNG (`127.0.0.1:8080`)** 服務皆處於運行狀態，此腳本會驗證實際聯網搜尋觸發與 3B 事實覆寫正確性：

```bash
uv run python tests/e2e_web_verify.py
```

### 3. 各核心模組獨立煙霧測試

```bash
# 語法編譯檢查
uv run python -m py_compile emotion_display.py ollama_ai.py tts_engine.py fast_apis.py web_tools.py memory_engine.py sherpa_voice.py

# 單獨測試 2x 超取樣向量情緒引擎與預覽圖生成
uv run python emotion_display.py

# 單獨測試串流女聲 TTS 切句與 miniaudio 解碼延遲
uv run python tts_engine.py

# 單獨測試 200ms 結構化即時 API（股價 / 新聞 / 天氣）
uv run python fast_apis.py

# 單獨測試本地 KWS 與 SenseVoice 模型載入
uv run python sherpa_voice.py

# 重建並驗證個人知識庫 SQLite 索引
uv run python memory_engine.py
```
