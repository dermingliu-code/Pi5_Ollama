"""
Author: Dr. Liu
用途: 真實端對端 (E2E) 驗證 Ollama 是否確實上網查證並給出正確時事回覆
執行: uv run python tests/e2e_web_verify.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ollama_ai
import web_tools

# 停用語音播報避免測試時干擾，但保留真實 SearXNG 與真實 Ollama 呼叫
ollama_ai.speak_async = lambda *a, **kw: None
ollama_ai.station_state["net_ok"] = True

# 清空智慧快取，避免讀到先前錯誤的殘留快取
if hasattr(ollama_ai, "smart_answer_cache"):
    ollama_ai.smart_answer_cache.clear()

# 包裝 search_web_searxng 記錄每次真實搜尋的呼叫與回傳
search_calls = []
_orig_search = web_tools.search_web_searxng

def _spy_search(query, *args, **kwargs):
    res = _orig_search(query, *args, **kwargs)
    search_calls.append((query, res))
    print(f"  [SPY SearXNG] query={query!r} -> {str(res)[:100]}...")
    return res

web_tools.search_web_searxng = _spy_search

TEST_CASES = [
    {
        "question": "現任美國總統是誰？",
        "must_search": True,
        "expect_any": ["川普", "特朗普", "Trump"],
        "forbid_any": ["拜登是現任"],
    },
    {
        "question": "上一任美國總統是誰？",
        "must_search": True,
        "expect_any": ["拜登", "Biden"],
        "forbid_any": ["上一任是川普", "前任是川普"],
    },
]

failed = 0
for idx, tc in enumerate(TEST_CASES, 1):
    search_calls.clear()
    q = tc["question"]
    print(f"\n=== 測試 {idx}: {q} ===")
    ans = ollama_ai.ask_local_ollama(q)
    print(f"  [Ollama 回覆] {ans}")

    if tc["must_search"] and not search_calls:
        print("  ❌ 失敗：完全沒有觸發 web_tools.search_web_searxng()！")
        failed += 1
        continue

    if not any(k.lower() in ans.lower() for k in tc["expect_any"]):
        print(f"  ❌ 失敗：回覆未包含預期關鍵字 {tc['expect_any']}")
        failed += 1
        continue

    if any(b.lower() in ans.lower() for b in tc["forbid_any"]):
        print(f"  ❌ 失敗：回覆包含錯誤舊記憶 {tc['forbid_any']}")
        failed += 1
        continue

    print("  ✅ 通過！(已確認真實聯網且回覆正確)")

if failed:
    print(f"\n🔴 共 {failed} 項 E2E 聯網查證測試失敗！")
    sys.exit(1)

print("\n🟢 全部 E2E 聯網查證測試通過！")
