"""
===========================================================================
 檔案名稱: image_viewer.py
 Author: Dr. Liu
 用途: 本地資料夾、SearXNG、Wikipedia 與 Wikimedia Commons 三層網路圖片搜尋，
       以及 Telegram 照片等比例渲染至 ST7789 TFT-LCD（含完整診斷日誌）
 獨立測試:
   uv run python image_viewer.py "玉山"
===========================================================================
"""

import io
import os
import re
from pathlib import Path
import requests
from PIL import Image, ImageDraw, ImageOps

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
BG_COLOR = (10, 14, 23)
MAX_DOWNLOAD_BYTES = 6 * 1024 * 1024  # 單張圖片上限 6MB

_WEB_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}
_WIKI_HEADERS = {
    "User-Agent": "AiStationLocalPro/1.0 (https://github.com/dermingliu-code/Pi5_Ollama) python-requests"
}

_LOCAL_IMAGE_DIRS = [
    Path(__file__).resolve().parent / "images",
    Path(__file__).resolve().parent / "photos",
    Path.home() / "Pictures",
]


def _log(msg: str):
    print(f"[IMG] {msg}", flush=True)


def _get_searxng_url() -> str:
    return os.getenv("SEARXNG_URL", "http://127.0.0.1:8080").rstrip("/")


def _headers_for_url(url: str) -> dict:
    low = (url or "").lower()
    if "wikimedia.org" in low or "wikipedia.org" in low:
        return _WIKI_HEADERS
    return _WEB_HEADERS


def extract_image_request(user_text: str) -> tuple[str, str]:
    """
    解析使用者是否要求顯示圖片。
    回傳 (source_mode, query)，source_mode 為 'local' | 'web' | 'auto' | ''
    """
    t = (user_text or "").strip(" 。，！？?!")
    if not any(k in t for k in ("圖片", "照片", "圖像", "長什麼樣子", "長怎樣", "看圖", "搜圖", "找圖")):
        return "", ""

    if any(k in t for k in ("本地", "本機", "相簿", "資料夾", "硬碟")):
        mode = "local"
    elif any(k in t for k in ("上網", "網路", "網上", "搜尋", "搜圖")):
        mode = "web"
    else:
        mode = "auto"

    q = re.sub(
        r"^(請|我想|我要|幫我|給我|可以|你可以)?(上網|網路|本地|本機)?(找一下|找一張|找|搜尋|搜|顯示|看一下|看一張|看|秀出)",
        "",
        t,
    )
    q = re.sub(r"(的)?(圖片|照片|圖像|長什麼樣子|長怎樣|看圖|搜圖|找圖)$", "", q).strip(" ：:，,的")
    return (mode, q) if len(q) >= 1 else ("", "")


def find_local_image(query: str, extra_dirs=None) -> Path | None:
    """在本地圖片目錄中依檔名關鍵字尋找最相符的圖片"""
    q_low = (query or "").strip().lower()
    if not q_low:
        return None
    dirs = list(_LOCAL_IMAGE_DIRS) + ([Path(d) for d in extra_dirs] if extra_dirs else [])
    for d in dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS and q_low in p.name.lower():
                _log(f"命中本地圖片: {p}")
                return p
    return None


def _download_image_bytes(url: str, timeout: float = 5.0) -> Image.Image | None:
    """安全下載網路圖片並轉為 PIL RGB Image（自動補全 https: 並依網域切換 User-Agent）"""
    if not url:
        return None
    if url.startswith("//"):
        url = "https:" + url
    if not url.startswith(("http://", "https://")):
        return None
    try:
        with requests.get(url, headers=_headers_for_url(url), timeout=timeout, stream=True) as resp:
            if resp.status_code != 200:
                _log(f"下載失敗 HTTP {resp.status_code}: {url[:80]}")
                return None
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if ctype.startswith("text/") or "svg" in ctype or "json" in ctype:
                _log(f"略過非點陣圖 ({ctype}): {url[:80]}")
                return None
            buf = io.BytesIO()
            total = 0
            for chunk in resp.iter_content(chunk_size=16384):
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    _log(f"跳過過大圖片 (>6MB): {url[:80]}")
                    return None
                buf.write(chunk)
            buf.seek(0)
            img = Image.open(buf)
            img.load()
            return img.convert("RGB")
    except Exception as e:
        _log(f"下載例外 ({url[:60]}): {type(e).__name__}: {e}")
        return None


def fetch_wikipedia_image(query: str, timeout: float = 5.0) -> Image.Image | None:
    """第二層備援：透過中文/英文 Wikipedia API 取得最相關詞條主圖"""
    for lang in ("zh", "en"):
        try:
            resp = requests.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": query,
                    "gsrlimit": 5,
                    "prop": "pageimages",
                    "pithumbsize": 600,
                    "format": "json",
                },
                headers=_WIKI_HEADERS,
                timeout=timeout,
            )
            if resp.status_code != 200:
                _log(f"Wikipedia({lang}) HTTP {resp.status_code}")
                continue
            pages = sorted(
                resp.json().get("query", {}).get("pages", {}).values(),
                key=lambda p: p.get("index", 999),
            )
            _log(f"Wikipedia({lang}) pages={len(pages)}")
            for page in pages:
                thumb = page.get("thumbnail", {}).get("source", "")
                if not thumb:
                    continue
                img = _download_image_bytes(thumb, timeout=timeout)
                if img is not None:
                    _log(f"Wikipedia({lang}) 命中詞條: {page.get('title', '')}")
                    return img
        except Exception as e:
            _log(f"Wikipedia({lang}) 例外: {type(e).__name__}: {e}")
    return None


def fetch_wikimedia_commons_image(query: str, timeout: float = 5.0) -> Image.Image | None:
    """第三層備援：直接搜尋 Wikimedia Commons 圖庫檔案"""
    try:
        resp = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": query,
                "gsrnamespace": 6,
                "gsrlimit": 5,
                "prop": "imageinfo",
                "iiprop": "url|mime",
                "iiurlwidth": 600,
                "format": "json",
            },
            headers=_WIKI_HEADERS,
            timeout=timeout,
        )
        if resp.status_code != 200:
            _log(f"Commons HTTP {resp.status_code}")
            return None
        pages = sorted(
            resp.json().get("query", {}).get("pages", {}).values(),
            key=lambda p: p.get("index", 999),
        )
        _log(f"Commons pages={len(pages)}")
        for page in pages:
            infos = page.get("imageinfo", [])
            if not infos:
                continue
            info = infos[0]
            mime = (info.get("mime") or "").lower()
            if not mime.startswith("image/") or "svg" in mime:
                continue
            img_url = info.get("thumburl") or info.get("url", "")
            img = _download_image_bytes(img_url, timeout=timeout)
            if img is not None:
                _log(f"Commons 命中檔案: {page.get('title', '')}")
                return img
    except Exception as e:
        _log(f"Commons 例外: {type(e).__name__}: {e}")
    return None


def fetch_web_image(query: str, timeout: float = 5.0) -> tuple[Image.Image | None, str]:
    """三層網路找圖：SearXNG -> Wikipedia -> Wikimedia Commons"""
    searxng_url = _get_searxng_url()
    try:
        resp = requests.get(
            f"{searxng_url}/search",
            params={"q": query, "categories": "images", "format": "json"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            data = resp.json()
            results = data.get("results", [])
            _log(f"SearXNG HTTP 200 | results={len(results)} | unresponsive={data.get('unresponsive_engines')}")
            seen_urls = set()
            attempts = 0
            for item in results[:20]:
                for key in ("thumbnail_src", "thumbnail", "img_src"):
                    candidate = (item.get(key) or "").strip()
                    if candidate.startswith("//"):
                        candidate = "https:" + candidate
                    if not candidate.startswith(("http://", "https://")) or candidate in seen_urls:
                        continue
                    if candidate.lower().split("?", 1)[0].endswith(".svg"):
                        continue
                    seen_urls.add(candidate)
                    attempts += 1
                    img = _download_image_bytes(candidate, timeout=timeout)
                    if img is not None:
                        return img, "網路搜尋"
                    if attempts >= 8:
                        break
                if attempts >= 8:
                    break
        else:
            _log(f"SearXNG HTTP {resp.status_code} ({searxng_url})")
    except Exception as e:
        _log(f"SearXNG 例外 ({searxng_url}): {type(e).__name__}: {e}")

    wiki_img = fetch_wikipedia_image(query, timeout=timeout)
    if wiki_img is not None:
        return wiki_img, "維基百科圖庫"

    commons_img = fetch_wikimedia_commons_image(query, timeout=timeout)
    if commons_img is not None:
        return commons_img, "維基共享圖庫"

    return None, ""


def render_image_frame(pil_img: Image.Image, width: int = 240, height: int = 320) -> Image.Image:
    """將圖片等比例縮放並居中放置於 ST7789 深色畫布（含極細科技邊框）"""
    canvas = Image.new("RGB", (width, height), BG_COLOR)
    fitted = ImageOps.contain(pil_img.convert("RGB"), (width - 8, height - 8), Image.Resampling.LANCZOS)
    ox = (width - fitted.width) // 2
    oy = (height - fitted.height) // 2
    canvas.paste(fitted, (ox, oy))
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([2, 2, width - 3, height - 3], radius=10, outline=(0, 180, 216), width=2)
    return canvas


def render_image_bytes(raw_bytes: bytes, width: int = 240, height: int = 320) -> Image.Image | None:
    """供 Telegram 傳送照片使用：直接將圖片二進位資料渲染為 ST7789 畫面"""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as raw:
            return render_image_frame(raw, width, height)
    except Exception as e:
        _log(f"render_image_bytes 失敗: {type(e).__name__}: {e}")
        return None


def get_image_for_display(
    query: str, source_mode: str = "auto", width: int = 240, height: int = 320
) -> tuple[Image.Image | None, str]:
    """統一入口：依 source_mode ('local'|'web'|'auto') 取得可直接丟給 disp.image() 的畫面"""
    _log(f"開始找圖 | query={query!r} | mode={source_mode}")
    if source_mode in ("local", "auto"):
        local_path = find_local_image(query)
        if local_path is not None:
            try:
                with Image.open(local_path) as raw:
                    return render_image_frame(raw, width, height), f"本地相簿（{local_path.name}）"
            except Exception as e:
                _log(f"讀取本地圖片失敗 ({local_path}): {e}")
        if source_mode == "local":
            return None, ""

    if source_mode in ("web", "auto"):
        web_img, web_src = fetch_web_image(query)
        if web_img is not None:
            _log(f"成功取得圖片 | 來源={web_src}")
            return render_image_frame(web_img, width, height), web_src

    _log(f"全部圖源皆失敗 | query={query!r}")
    return None, ""


if __name__ == "__main__":
    import sys
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass
    os.makedirs("images", exist_ok=True)
    os.makedirs("logs/image_preview", exist_ok=True)
    q = sys.argv[1] if len(sys.argv) > 1 else "玉山"
    img, src = get_image_for_display(q, source_mode="auto", width=240, height=320)
    if img:
        out = "logs/image_preview/test_result.png"
        img.save(out)
        print(f"✅ 找圖成功！關鍵字: {q!r} | 來源: {src} | 預覽圖: {out}")
    else:
        print(f"❌ 找不到「{q}」的圖片，請查看上方 [IMG] 紀錄。")
