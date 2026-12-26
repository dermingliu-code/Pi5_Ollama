---
name: pi5-ollama-clean-git-deploy
description: 清除舊 Git 設定、以嚴格白名單篩選 Ollama 專案檔案、生成專業 README.md 並安全推送至 GitHub (Pi5_Ollama)
target_repo: git@github.com:dermingliu-code/Pi5_Ollama.git
workdir: /home/dmliu/visual_record
---

# 角色與目標
你是資深 DevOps 與嵌入式邊緣 AI 工程師。請在 `/home/dmliu/visual_record` 目錄下，安全地將 **AiStation Local Pro (Pi5_Ollama)** 相關程式碼整理、撰寫高水準 `README.md` 並推送到 GitHub。

## 嚴格安全護欄 (NEVER / ALWAYS)
- **NEVER** 上傳 `.env`、任何 API Key / Token / 密碼、`.venv/`、`logs/`、`data/`、`mp3/`、`*.db`、`*.sqlite3`、`*.onnx`、`*.bin`、`*.mp3`、`*.wav`、`*.jpg`、`*.png`、`*.bak` 或任何超過 5MB 的檔案。
- **NEVER** 刪除目錄內的任何原始程式碼或模型檔（僅允許刪除 `.git` 資料夾以重置 Git）。
- **ALWAYS** 在 `git commit` 前執行體積與敏感字樣掃描，確認暫存區（staged files）100% 僅包含本專案程式碼與文件。
- **ALWAYS** 使用 SSH 遠端網址 `git@github.com:dermingliu-code/Pi5_Ollama.git`。

<workflow>
### 步驟 1：盤點 Ollama 相關檔案
1. 檢查 `ollama_ai.py` 的 `import` 清單與同目錄下的輔助腳本，列出所有屬於 `AiStation Local Pro` 的核心模組與測試檔，至少涵蓋：
   - 核心程式：`ollama_ai.py`, `tts_engine.py`, `fast_apis.py`, `web_tools.py`, `memory_engine.py`（若目錄中存在其他被 `ollama_ai.py` 匯入的自訂 `.py` 模組一併納入）
   - 測試與工具：`tests/test_ollama_ai.py`, `tests/e2e_web_verify.py`, `sync_project_knowledge.sh`（若存在）
   - 環境與設定：`pyproject.toml`, `uv.lock`（若存在）, `.gitignore`, `README.md`, `AGY_GIT_DEPLOY.md`
   - 知識庫範本：`knowledge/*.md`（先檢查無個資/金鑰才納入）
2. 根據 `.env` 的鍵名自動產出一份不含真實金鑰的 `.env.example`（所有值清空或改為佔位符，例如 `TELEGRAM_BOT_TOKEN=your_token_here`）。

### 步驟 2：清除現有 Git 設定並建立白名單 `.gitignore`
1. 執行 `rm -rf .git` 徹底清除舊的 Git 追蹤與暫存紀錄。
2. 建立「嚴格白名單制」`.gitignore`：
   - 第一行寫 `*` 預設忽略目錄下所有檔案與資料夾。
   - 僅使用 `!` 逐一放行步驟 1 盤點確認的 Ollama 專案檔案與必要子目錄（例如 `!tests/`, `!tests/test_ollama_ai.py`, `!tests/e2e_web_verify.py`, `!knowledge/`, `!knowledge/*.md`）。
   - 明確在末尾再次排除 `*.env`、`!.env.example`、`__pycache__/`、`*.pyc`。

### 步驟 3：撰寫專業版 `README.md`
閱讀步驟 1 盤點出的所有核心 `.py` 檔案實際內容，撰寫一份結構嚴謹、排版精美的繁體中文 `README.md`，必須包含：
1. **專案標題與簡介**：AiStation Local Pro — 基於 Raspberry Pi 5B + Ollama (`qwen2.5:3b`) 的低延遲邊緣 AI 語音助理（Author: Dr. Liu）。
2. **核心亮點與架構圖（ASCII 或 Mermaid）**：
   - 臺灣清晰明亮女聲串流管線（`tts_engine.py`：`edge-tts` `zh-TW-HsiaoChenNeural` + `miniaudio` 記憶體解碼 + 400ms DAC 喚醒緩衝 + 首句搶先播報）。
   - 雙軌即時聯網檢索（`fast_apis.py` 200ms 氣象/一週預報/台美股/新聞 RSS + `web_tools.py` SearXNG 引擎篩選、年份補全與 3B 事實覆寫）。
   - 本地 KWS 喚醒（「老法師」）與語音打斷（Barge-in）、ST7789 動態卡片與晨間主動簡報。
   - Telegram 雙向控制、知識庫熱重載與 Antigravity CLI (`/agy`) 安全橋接。
3. **檔案結構與模組說明表**：使用 Markdown 表格完整呈現**每一個本次上傳至 GitHub 的檔案**與其職責。
4. **快速部署與執行指南**：`uv` 環境安裝、`.env.example` 設定說明、`systemd` 24/7 守護服務設定。
5. **驗證與測試指令**：列出 `unittest`（20 項單元測試）與 `e2e_web_verify.py`（真實聯網查證測試）指令。

### 步驟 4：初始化 Git、安全檢查並推送至 GitHub
1. 執行 `git init -b main` 並綁定遠端：
   `git remote add origin git@github.com:dermingliu-code/Pi5_Ollama.git`
2. 執行 `git add .` 後，執行**強制安全檢查**：
   - 印出 `git status --short` 與 `git ls-files` 清單。
   - 檢查所有 staged 檔案大小，確認沒有任何檔案 > 1MB，且沒有 `.env` 或任何真實 Token/Key 字串。
   - 執行 `uv run python -m unittest tests/test_ollama_ai.py` 確認專案程式碼完整可過測試。
3. 由你撰寫專業的 Conventional Commit 訊息（涵蓋本次初始架構與模組摘要）並執行 `git commit`。
4. 執行 `git push -u origin main --force`（因遠端為全新或需覆寫舊測試紀錄；若遠端有需保留檔案則改用 `pull --rebase` 後 `push`）。
5. 最後輸出完整報告：列出所有已上傳檔案清單、總檔案數、總容量、Commit Hash 與 GitHub 倉庫網址。
</workflow>
