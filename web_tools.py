"""
===========================================================================
 檔案名稱: web_tools.py
 用途: AiStation Local Pro (ollama_ai.py) 專屬輕量網路工具模組
 功能:
   1. 台股 / 美股 / 大盤即時報價 (yfinance history + info 雙層取價)
   2. 台灣即時新聞頭條 (中央社 RSS / feedparser)
   3. 乾淨網頁正文爬蟲 (Jina Reader 免依賴優先 + 本機簡易清理備援)
   4. 本地 SearXNG 即時網路搜尋 (開放式即時資訊查詢，免 API 費)
   5. 內建 Ollama (/api/chat) Tool Calling 獨立測試範例

 安裝相依套件:
   uv pip install yfinance feedparser beautifulsoup4
 獨立測試執行:
   uv run python web_tools.py
===========================================================================
"""

import json
import os
import re
import time
import requests

_searx_session = requests.Session()
_searx_cache = {}

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b").strip()
SEARXNG_URL = os.environ.get("SEARXNG_URL", "http://127.0.0.1:8080/search").strip()

# 常用台美股中文別名對照表（方便語音直接喊公司名稱）
STOCK_ALIASES = {
    "台積電": "2330.TW",
    "鴻海": "2317.TW",
    "聯發科": "2454.TW",
    "廣達": "2382.TW",
    "台達電": "2308.TW",
    "大盤": "^TWII",
    "加權指數": "^TWII",
    "台灣五十": "0050.TW",
    "輝達": "NVDA",
    "蘋果": "AAPL",
    "特斯拉": "TSLA",
    "標普": "^GSPC",
    "那斯達克": "^IXIC",
}


# ================= 工具 1：股票與大盤查詢 (yfinance) =================
def get_stock_price(symbol: str) -> str:
    """查詢台股、美股或大盤指數的最新報價與漲跌幅"""
    try:
        import yfinance as yf
    except ImportError:
        return "尚未安裝 yfinance，請執行 uv pip install yfinance。"

    raw = (symbol or "").strip().upper()
    for name, code in STOCK_ALIASES.items():
        if name in symbol:
            raw = code
            break
    if re.fullmatch(r"\d{4,6}", raw):
        raw = f"{raw}.TW"

    try:
        ticker = yf.Ticker(raw)
        price, prev = None, None

        # 優先使用 history(period="5d")：速度快、無棄用警告，盤後/週末皆有值
        hist = ticker.history(period="5d")
        if hist is not None and not hist.empty and "Close" in hist.columns:
            closes = hist["Close"].dropna()
            if len(closes) >= 1:
                price = float(closes.iloc[-1])
            if len(closes) >= 2:
                prev = float(closes.iloc[-2])

        # 備援：若 history 不足則改查 ticker.info
        if price is None or prev is None:
            info = ticker.info or {}
            if price is None:
                price = info.get("currentPrice") or info.get("regularMarketPrice")
            if prev is None:
                prev = info.get("previousClose") or info.get("regularMarketPreviousClose")

        if price is None:
            return f"查無代號 {raw} 的報價資料。"

        if prev and prev > 0:
            diff = price - prev
            pct = (diff / prev) * 100.0
            trend = "上漲" if diff > 0 else "下跌" if diff < 0 else "平盤"
            return f"{raw} 最新價格 {price:.2f}，較前日{trend} {abs(diff):.2f} 點，幅度 {abs(pct):.2f}%。"
        return f"{raw} 最新價格為 {price:.2f}。"
    except Exception as e:
        return f"查詢 {raw} 失敗：{e}"


def quick_stock_voice_query(voice_text: str) -> str:
    """提供給 ollama_ai.py 語音直達使用的快捷解析函式"""
    for name, code in STOCK_ALIASES.items():
        if name in voice_text:
            return get_stock_price(code)
    m = re.search(r"\b(\d{4,6}(?:\.TW)?|[A-Z]{1,5})\b", voice_text.upper())
    if m:
        return get_stock_price(m.group(1))
    return get_stock_price("^TWII")


# ================= 工具 2：台灣即時新聞頭條 (RSS) =================
def get_taiwan_news(category: str = "general", limit: int = 3) -> str:
    """透過 RSS 擷取台灣最新新聞標題（預設中央社，無反爬蟲風險）"""
    try:
        import feedparser
    except ImportError:
        return "尚未安裝 feedparser，請執行 uv pip install feedparser。"

    rss_map = {
        "general": "https://feeds.feedburner.com/rsscna/mainland",
        "finance": "https://feeds.feedburner.com/rsscna/finance",
        "tech": "https://feeds.feedburner.com/rsscna/technology",
        "intworld": "https://feeds.feedburner.com/rsscna/intworld",
    }
    url = rss_map.get(category.lower(), "https://feeds.feedburner.com/rsscna/finance")
    try:
        feed = feedparser.parse(url)
        entries = (feed.entries or [])[:max(1, min(5, int(limit)))]
        if not entries:
            return "目前無法取得最新新聞頭條。"
        titles = [f"第{i+1}則，{e.title.strip()}" for i, e in enumerate(entries) if getattr(e, "title", None)]
        return "；".join(titles) + "。"
    except Exception as e:
        return f"新聞擷取失敗：{e}"


# ================= 工具 3：輕量網頁正文爬蟲 =================
def fetch_webpage_text(url: str, max_chars: int = 450) -> str:
    """擷取指定網址的乾淨正文（優先使用免依賴 Jina Reader，失敗時自動降級本機解析）"""
    target = (url or "").strip()
    if not target.startswith(("http://", "https://")):
        return "網址格式錯誤，必須以 http:// 或 https:// 開頭。"

    # 策略 A：Jina Reader（自動去廣告與標籤，適合樹莓派）
    try:
        r = requests.get(f"https://r.jina.ai/{target}", timeout=10, headers={"Accept": "text/plain"})
        if r.ok and r.text.strip():
            clean = re.sub(r"\s+", " ", r.text).strip()
            return clean[:max_chars]
    except Exception:
        pass

    # 策略 B：本機 requests + BeautifulSoup 備援
    try:
        r = requests.get(target, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(r.text, "html.parser")
            for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
                tag.decompose()
            text = " ".join(soup.get_text().split())
        except ImportError:
            text = re.sub(r"<[^>]+>", " ", r.text)
            text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars] if text else "網頁無可讀取文字內容。"
    except Exception as e:
        return f"網頁擷取失敗：{e}"


# ================= 工具 4：本地 SearXNG 即時網路搜尋 =================

SEARXNG_ENGINES = os.environ.get("SEARXNG_ENGINES", "google cse,brave").strip()
SEARXNG_TIMEOUT = float(os.environ.get("SEARXNG_TIMEOUT", "5.0"))
_BLOCKED_DOMAINS = (
    "kknews.cc", "read01.com", "iter01.com", "daydaynews.cc",
    "zhidao.baidu.com", "pinterest.com", "tiktok.com", "instagram.com",
)


def _clean_snippet(text: str, max_len: int = 115) -> str:
    """移除 HTML、網址與雜訊空白，保留高密度純文字供 3B 模型閱讀"""
    t = re.sub(r"<[^>]+>", " ", text or "")
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"[\r\n\t]+", " ", t)
    t = re.sub(r"\s{2,}", " ", t).strip(" .-·|")
    return (t[:max_len] + "…") if len(t) > max_len else t


def _clean_title(text: str, max_len: int = 36) -> str:
    t = _clean_snippet(text, max_len=80)
    t = re.sub(r"\s*[-－—|｜]\s*(維基百科，自由的百科全書|维基百科，自由的百科全书|維基百科|维基百科)$", "", t)
    return (t[:max_len] + "…") if len(t) > max_len else t


def search_web_searxng(query: str, max_results: int = 3, limit: int = None) -> str:
    """呼叫本機 SearXNG（鎖定高穩定引擎 + 繁中 + 去重 + 430字高密度預算控制）"""
    if limit is not None:
        max_results = int(limit)
    q = (query or "").strip(" ？?。！!，,\t\r\n")
    if not q:
        return "未提供搜尋關鍵字。"
    base_url = (
        globals().get("SEARXNG_URL")
        or os.environ.get("SEARXNG_URL", "http://127.0.0.1:8080/search")
    ).strip()
    if not base_url.endswith("/search"):
        base_url = base_url.rstrip("/") + "/search"

    params = {
        "q": q,
        "format": "json",
        "language": "zh-TW",
        "safesearch": 0,
    }
    if SEARXNG_ENGINES:
        params["engines"] = SEARXNG_ENGINES
    # 僅在明確詢問即時突發新聞時限制 time_range，避免將維基百科等權威最新條目過濾掉
    if any(k in q for k in ("剛剛", "今日新聞", "最新新聞", "本週新聞", "快訊")):
        params["time_range"] = "week"

    try:
        r = _searx_session.get(base_url, params=params, timeout=SEARXNG_TIMEOUT)
        r.raise_for_status()
        results = r.json().get("results") or []
        if not results and "engines" in params:
            fallback_params = {k: v for k, v in params.items() if k != "engines"}
            r2 = _searx_session.get(base_url, params=fallback_params, timeout=SEARXNG_TIMEOUT)
            if r2.ok:
                results = r2.json().get("results") or []
    except Exception as e:
        return f"搜尋連線失敗：{e}"

    seen_titles = set()
    lines = []
    total_chars = 0
    for item in results:
        url = (item.get("url") or "").lower()
        if any(bad in url for bad in _BLOCKED_DOMAINS):
            continue
        title = _clean_title(item.get("title", ""), max_len=36)
        content = _clean_snippet(item.get("content", ""), max_len=115)
        if not title and not content:
            continue
        sig = re.sub(r"\W+", "", title.lower())[:12]
        if sig and sig in seen_titles:
            continue
        seen_titles.add(sig)
        entry = f"{len(lines)+1}. {title}：{content}" if content else f"{len(lines)+1}. {title}"
        if total_chars + len(entry) > 430 and lines:
            break
        lines.append(entry)
        total_chars += len(entry)
        if len(lines) >= max_results:
            break

    return "\n".join(lines) if lines else "查無相關網路資訊。"


WEB_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "查詢台股、美股或台灣加權指數最新報價與漲跌幅",
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string", "description": "股票中文名稱或代號，例如台積電、2330、NVDA、大盤"}},
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_taiwan_news",
            "description": "取得台灣最新即時新聞頭條",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "description": "新聞類別：general、finance、tech、intworld"},
                    "limit": {"type": "integer", "description": "則數（1~5）"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_webpage_text",
            "description": "讀取指定 http/https 網址的乾淨正文內容",
            "parameters": {
                "type": "object",
                "properties": {"url": {"type": "string", "description": "完整網址"}},
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_web_searxng",
            "description": "透過本機 SearXNG 即時搜尋最新網路資訊與時事事實",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜尋關鍵字"},
                    "limit": {"type": "integer", "description": "回傳筆數，預設 3"},
                },
                "required": ["query"],
            },
        },
    },
]

TOOL_DISPATCH = {
    "get_stock_price": lambda args: get_stock_price(args.get("symbol", "")),
    "get_taiwan_news": lambda args: get_taiwan_news(args.get("category", "general"), int(args.get("limit", 3))),
    "fetch_webpage_text": lambda args: fetch_webpage_text(args.get("url", "")),
    "search_web_searxng": lambda args: search_web_searxng(args.get("query", ""), limit=int(args.get("limit", 3))),
}


def ask_ollama_with_tools(user_prompt: str, model: str = OLLAMA_MODEL) -> str:
    """示範 Ollama 自動決定呼叫上述網路工具，並整理成適合 TTS 播報的臺灣口語"""
    messages = [
        {
            "role": "system",
            "content": "你是劉老師的語音助理「老法師」，請一律使用臺灣繁體中文自然口語回答，不使用 Markdown，控制在 100 字以內。",
        },
        {"role": "user", "content": user_prompt},
    ]

    r1 = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": model, "messages": messages, "tools": WEB_TOOLS_SCHEMA, "stream": False},
        timeout=25,
    )
    r1.raise_for_status()
    msg = r1.json().get("message", {})
    tool_calls = msg.get("tool_calls") or []

    if not tool_calls:
        return (msg.get("content") or "").strip()

    messages.append(msg)
    for tc in tool_calls:
        fn = tc.get("function", {})
        name = fn.get("name", "")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            args = json.loads(args)
        handler = TOOL_DISPATCH.get(name)
        result = handler(args) if handler else f"未知工具: {name}"
        print(f"  [Tool 執行] {name}({args}) -> {result}")
        messages.append({"role": "tool", "name": name, "content": result})

    r2 = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={"model": model, "messages": messages, "stream": False},
        timeout=25,
    )
    r2.raise_for_status()
    return (r2.json().get("message", {}).get("content") or "").strip()


if __name__ == "__main__":
    print("=== 1. 直接測試股票、新聞與本地 SearXNG ===")
    print("台積電:", get_stock_price("台積電"))
    print("財經新聞:", get_taiwan_news("finance", limit=2))
    print("SearXNG:", search_web_searxng("樹莓派 5 特色", limit=2))

    print(f"\n=== 2. 測試 Ollama ({OLLAMA_MODEL}) 自動呼叫 SearXNG ===")
    print("AI 回覆:", ask_ollama_with_tools("幫我上網搜尋一下樹莓派 5 跟 4 代最大的差別是什麼？"))
