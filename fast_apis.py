"""
===========================================================================
 檔案名稱: fast_apis.py
 Author: Dr. Liu
 用途: AiStation Local Pro 輕量結構化即時 API (天氣 / 台美股 / 台灣新聞 RSS)
 獨立測試:
   uv run python fast_apis.py
===========================================================================
"""

import re
import time
import xml.etree.ElementTree as ET
import requests

_SESSION = requests.Session()
_SESSION.headers.update({"User-Agent": "Mozilla/5.0 (AiStation-Local-Pro)"})

STOCK_MAP = {
    "大盤": ("^TWII", "台灣加權指數"),
    "加權": ("^TWII", "台灣加權指數"),
    "台股": ("^TWII", "台灣加權指數"),
    "台積電": ("2330.TW", "台積電"),
    "鴻海": ("2317.TW", "鴻海"),
    "聯發科": ("2454.TW", "聯發科"),
    "台達電": ("2308.TW", "台達電"),
    "輝達": ("NVDA", "輝達"),
    "蘋果": ("AAPL", "蘋果"),
}

WMO_DESC = {
    0: "晴朗", 1: "大致晴朗", 2: "多雲時晴", 3: "陰天",
    45: "有霧", 48: "濃霧", 51: "毛毛雨", 53: "小雨", 55: "陣雨",
    61: "小雨", 63: "中雨", 65: "大雨", 80: "短暫陣雨", 81: "陣雨", 95: "雷陣雨",
}


CITY_COORDS = {
    "台北": (25.0330, 121.5654, "台北"), "臺北": (25.0330, 121.5654, "台北"),
    "內湖": (25.0697, 121.5889, "台北內湖"), "新北": (25.0120, 121.4657, "新北"),
    "桃園": (24.9936, 121.3010, "桃園"), "新竹": (24.8138, 120.9675, "新竹"),
    "台中": (24.1477, 120.6736, "台中"), "臺中": (24.1477, 120.6736, "台中"),
    "台南": (22.9997, 120.2270, "台南"), "臺南": (22.9997, 120.2270, "台南"),
    "高雄": (22.6273, 120.3014, "高雄"), "宜蘭": (24.7570, 121.7530, "宜蘭"),
    "花蓮": (23.9872, 121.6015, "花蓮"), "台東": (22.7583, 121.1444, "台東"),
    "東京": (35.6762, 139.6503, "東京"), "大阪": (34.6937, 135.5023, "大阪"),
}


def _resolve_city_coords(city: str):
    c = (city or "台北").strip()
    for k, v in CITY_COORDS.items():
        if k in c:
            return v
    rg = _SESSION.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": c, "count": 1, "language": "zh"},
        timeout=3.0,
    )
    rg.raise_for_status()
    res = rg.json().get("results") or []
    if not res:
        return None
    loc = res[0]
    return loc["latitude"], loc["longitude"], (loc.get("name") or c)


def fetch_stock_quote(user_text: str):
    """透過 Yahoo Finance Chart JSON 取得即時報價（約 200ms）"""
    sym, name = None, None
    for k, (s, n) in STOCK_MAP.items():
        if k in user_text:
            sym, name = s, n
            break
    if not sym:
        m = re.search(r"\b(\d{4})\b", user_text)
        if m:
            sym, name = f"{m.group(1)}.TW", f"股票代號 {m.group(1)}"
    if not sym:
        return None
    try:
        r = _SESSION.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
            params={"interval": "1d", "range": "2d"},
            timeout=2.5,
        )
        r.raise_for_status()
        meta = r.json()["chart"]["result"][0]["meta"]
        price = float(meta["regularMarketPrice"])
        prev = float(meta.get("chartPreviousClose") or meta.get("previousClose") or price)
        diff = price - prev
        pct = (diff / prev * 100.0) if prev else 0.0
        trend = "上漲" if diff > 0 else ("下跌" if diff < 0 else "平盤")
        unit = "點" if sym.startswith("^") else "元"
        return f"{name}目前報價 {price:.1f} {unit}，{trend} {abs(diff):.1f} {unit}，幅度 {abs(pct):.2f}%。"
    except Exception:
        return None


def fetch_tw_news(limit: int = 3):
    """透過 Google News 台灣繁中 RSS 取得即時頭條（約 250ms）"""
    try:
        r = _SESSION.get(
            "https://news.google.com/rss?hl=zh-TW&gl=TW&ceid=TW:zh-Hant",
            timeout=2.5,
        )
        r.raise_for_status()
        root = ET.fromstring(r.content)
        titles = []
        for item in root.findall(".//item")[:limit]:
            t = (item.findtext("title") or "").strip()
            t = re.sub(r"\s*-\s*[^-]+$", "", t).strip()
            if t:
                titles.append(t)
        if not titles:
            return None
        return "目前最新頭條新聞：" + "；".join(titles) + "。"
    except Exception:
        return None


def fetch_global_weather(city: str):
    """透過 Open-Meteo Geocoding + Forecast API 取得全球天氣（約 300ms）"""
    city = (city or "").strip()
    if not city:
        return None
    try:
        rg = _SESSION.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "zh"},
            timeout=2.0,
        )
        rg.raise_for_status()
        res = (rg.json().get("results") or [])
        if not res:
            return None
        loc = res[0]
        lat, lon = loc["latitude"], loc["longitude"]
        loc_name = loc.get("name") or city
        rw = _SESSION.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,weather_code",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto", "forecast_days": 1,
            },
            timeout=2.0,
        )
        rw.raise_for_status()
        data = rw.json()
        cur = data.get("current", {})
        daily = data.get("daily", {})
        temp = cur.get("temperature_2m", "--")
        hum = cur.get("relative_humidity_2m", "--")
        desc = WMO_DESC.get(int(cur.get("weather_code", 0)), "多雲")
        pop = (daily.get("precipitation_probability_max") or ["--"])[0]
        return f"{loc_name}目前{desc}，氣溫 {temp} 度，濕度 {hum}%，今日降雨機率 {pop}%。"
    except Exception:
        return None



def fetch_weekly_weather(city: str = "台北", days: int = 7):
    """透過 Open-Meteo 取得未來 7 天精準預報（約 300ms）"""
    city = (city or "台北").strip()
    try:
        resolved = _resolve_city_coords(city)
        if not resolved:
            return None
        lat, lon, loc_name = resolved
        rw = _SESSION.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                "timezone": "auto",
                "forecast_days": max(3, min(7, days)),
            },
            timeout=2.5,
        )
        rw.raise_for_status()
        d = rw.json().get("daily", {})
        dates = d.get("time") or []
        codes = d.get("weather_code") or []
        tmax = d.get("temperature_2m_max") or []
        tmin = d.get("temperature_2m_min") or []
        pops = d.get("precipitation_probability_max") or []
        if not dates:
            return None

        # 精簡彙整前 3 天明細 ＋ 後續 4 天溫度與降雨趨勢，兼顧資訊完整與語音流暢度
        day_labels = ["今天", "明天", "後天"]
        parts = []
        for i in range(min(3, len(dates))):
            desc = WMO_DESC.get(int(codes[i]), "多雲")
            parts.append(f"{day_labels[i]}{desc}{round(tmin[i])}到{round(tmax[i])}度降雨{pops[i]}%")
        if len(dates) > 3:
            rest_min = round(min(tmin[3:]))
            rest_max = round(max(tmax[3:]))
            max_pop = max(pops[3:])
            rain_hint = "有降雨機會" if max_pop >= 40 else "大多穩定"
            parts.append(f"後續四天{rest_min}到{rest_max}度，{rain_hint}")
        return f"{loc_name}未來一週天氣預報：" + "；".join(parts) + "。"
    except Exception:
        return None


def try_fast_structured_answer(user_text: str):
    """依語意分流至輕量結構化 API，命中即回傳 (口語回覆, 類別)，未命中回傳 (None, '')"""
    t = (user_text or "").strip()
    if not t:
        return None, ""
    if any(k in t for k in ("股價", "股票", "大盤", "加權", "台股", "台積電", "鴻海", "聯發科", "台達電")):
        ans = fetch_stock_quote(t)
        if ans:
            return ans, "財經API"
    if any(k in t for k in ("新聞", "頭條", "快訊")) and len(t) <= 16:
        ans = fetch_tw_news(limit=3)
        if ans:
            return ans, "新聞RSS"
    if any(k in t for k in ("一週", "一周", "這週", "這周", "未來", "預報", "預測", "明天", "後天")) and any(k in t for k in ("天氣", "氣溫", "下雨", "氣象")):
        m_city = re.search(r"([\u4e00-\u9fffA-Za-z]{2,6}?)(?:的)?(?:未來|一週|一周|這週|這周|本週|本周|天氣|氣象)", t)
        city = re.sub(r"^(請問|幫我查|查一下|查詢|目前|現在)", "", m_city.group(1)).strip() if m_city else "台北"
        if len(city) < 2 or city in ("未來", "一週", "一周", "今天", "明天"):
            city = "台北"
        ans = fetch_weekly_weather(city, days=7)
        if ans:
            return ans, "一週氣象API"
    m_w = re.search(r"([\u4e00-\u9fffA-Za-z]{2,8}?)(?:的)?(?:現在|今天|目前)?(?:天氣|氣溫|會不會下雨)", t)
    if m_w and not any(loc in t for loc in ("內湖", "室內", "房間", "屋內")):
        city = re.sub(r"^(請問|幫我查|查一下|查詢|目前|現在)", "", m_w.group(1)).strip()
        if len(city) >= 2:
            ans = fetch_global_weather(city)
            if ans:
                return ans, "氣象API"
    return None, ""


if __name__ == "__main__":
    for q in ("台積電股價", "最新新聞", "東京天氣"):
        t0 = time.time()
        ans, cat = try_fast_structured_answer(q)
        print(f"[{cat or 'MISS'}] {q} ({(time.time()-t0)*1000:.0f}ms) -> {ans}")
