#!/usr/bin/env bash
# ===========================================================================
# 檔案名稱: push_github.sh
# Author: Dr. Liu
# 用途: AiStation Local Pro (Pi5_Ollama) 安全稽核、單元測試與一鍵推送腳本
# 用法:
#   ./push_github.sh                             # 互動式輸入 commit 訊息
#   ./push_github.sh "fix: 修正某某功能"          # 直接帶入 commit 訊息
#   ./push_github.sh --e2e                       # 加跑真實 E2E 聯網測試 (互動式訊息)
#   ./push_github.sh --e2e "feat: 優化聯網檢索"   # 加跑真實 E2E 並直接推送
# ===========================================================================

set -euo pipefail

cd "$(dirname "$0")"

# 解析參數（支援 --e2e 放在任意位置）
RUN_E2E=false
COMMIT_MSG=""
for arg in "$@"; do
  if [ "$arg" = "--e2e" ]; then
    RUN_E2E=true
  elif [ -z "$COMMIT_MSG" ]; then
    COMMIT_MSG="$arg"
  fi
done

echo "=========================================="
echo " 🚀 Pi5_Ollama 安全稽核與一鍵推送流程"
if [ "$RUN_E2E" = true ]; then
  echo " 模式: 完整驗證 (Unit Test + E2E 聯網查證)"
else
  echo " 模式: 快速驗證 (Unit Test)"
fi
echo "=========================================="

# 1. 檢查是否有變更（受 .gitignore 白名單保護）
if [ -z "$(git status --porcelain)" ]; then
  echo "ℹ️ 工作區目前沒有任何需要提交的變更，結束流程。"
  exit 0
fi

# 2. 加入暫存區（僅納入白名單放行與已追蹤檔案）
git add .

STAGED_FILES=$(git diff --cached --name-only)
if [ -z "$STAGED_FILES" ]; then
  echo "ℹ️ 暫存區為空，沒有可提交的檔案。"
  exit 0
fi

# 3. 敏感檔與大型二進位檔稽核
echo "🔍 [1/3] 執行敏感檔與大檔體積稽核..."
SENSITIVE=$(echo "$STAGED_FILES" | grep -iE "(^|/)\.env$|\.key$|\.pem$|\.db$|\.sqlite|\.onnx$|\.bin$|\.mp3$|\.wav$|\.log$|\.bak$" || true)
if [ -n "$SENSITIVE" ]; then
  echo "❌ 稽核失敗！偵測到敏感或禁止上傳的檔案："
  echo "$SENSITIVE"
  git reset --quiet
  echo "🛡️ 已自動取消暫存 (git reset)，請檢查 .gitignore。"
  exit 1
fi

# 檢查單檔是否超過 1MB (1048576 bytes)
OVERSIZE=""
while IFS= read -r f; do
  if [ -f "$f" ]; then
    SIZE=$(stat -c%s "$f" 2>/dev/null || wc -c < "$f")
    if [ "$SIZE" -gt 1048576 ]; then
      OVERSIZE+="${f} ($((SIZE / 1024)) KB)\n"
    fi
  fi
done <<< "$STAGED_FILES"

if [ -n "$OVERSIZE" ]; then
  echo -e "❌ 稽核失敗！發現超過 1MB 的檔案：\n$OVERSIZE"
  git reset --quiet
  echo "🛡️ 已自動取消暫存 (git reset)。"
  exit 1
fi
echo "✅ 敏感檔與體積稽核通過！"

# 4. 執行單元回歸測試
echo ""
echo "🧪 [2/3] 執行單元回歸測試 (tests/test_ollama_ai.py)..."
if ! uv run python -m unittest tests/test_ollama_ai.py; then
  echo "❌ 單元測試未通過！已中止推送。"
  git reset --quiet
  echo "🛡️ 已自動取消暫存 (git reset)，請修正後再試。"
  exit 1
fi
echo "✅ 全部單元測試通過！"

# 5. 選配：執行真實 E2E 聯網查證測試
if [ "$RUN_E2E" = true ]; then
  echo ""
  echo "🌐 [2.5/3] 執行真實端對端聯網查證 (tests/e2e_web_verify.py)..."
  if ! uv run python tests/e2e_web_verify.py; then
    echo "❌ E2E 聯網查證未通過！已中止推送。"
    git reset --quiet
    echo "🛡️ 已自動取消暫存 (git reset)，請排查後再試。"
    exit 1
  fi
  echo "✅ E2E 聯網查證全部通過！"
fi

# 6. 顯示本次待上傳清單並輸入 Commit 訊息
echo ""
echo "📋 [3/3] 本次待提交檔案摘要："
git diff --cached --stat

echo ""
if [ -z "$COMMIT_MSG" ]; then
  read -r -p "✏️ 請輸入 Commit 訊息 (直接按 Enter 取消推送): " COMMIT_MSG
fi

if [ -z "${COMMIT_MSG// /}" ]; then
  git reset --quiet
  echo "🛑 未輸入 Commit 訊息，已取消暫存並中止推送。"
  exit 0
fi

# 7. 提交並推送至 GitHub
git commit -m "$COMMIT_MSG"
echo ""
echo "☁️ 正在推送至 origin main..."
git push origin main

echo ""
echo "=========================================="
echo " 🎉 推送成功！最新提交紀錄："
git log -1 --oneline
echo "=========================================="
