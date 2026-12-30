"""
===========================================================================
 檔案名稱: image_viewer.py
 Author: Dr. Liu
 用途: 本地資料夾、SearXNG 與 Wikipedia 備援圖片搜尋，以及 Telegram 照片
       等比例渲染至 ST7789 TFT-LCD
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

SEARXNG_URL = os.getenv("SEARXNG_URL", "http://127.0.0.1:8080").rstrip("/")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
BG_COLOR = (10, 14, 23)
MAX_DOWNLOAD_BYTES = 6 * 1024 * 1024  # 單張圖片上限 6MB

_HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux aarch64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}

_LOCAL_IMAGE_DIRS = [
    Path(__file__).resolve().parent / "images",
    Path(__file__).resolve().parent / "photos",
    Path.home() / "Pictures",
]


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
                return p
    return None


def _download_image_bytes(url: str, timeout: float = 5.0) -> Image.Image | None:
    """安全下載網路圖片並轉為 PIL RGB Image（自動補全 https: 並含大小/逾時保護）"""
    if not url:
        return None
    if url.startswith("//"):
        url = "https:" + url
    if not url.startswith(("http://", "https://")):
        return None
    try:
        with requests.get(url, headers=_HTTP_HEADERS, timeout=timeout, stream=True) as resp:
            resp.raise_for_status()
            buf = io.BytesIO()
            total = 0
            for chunk in resp.iter_content(chunk_size=16384):
                total += len(chunk)
                if total > MAX_DOWNLOAD_BYTES:
                    return None
                buf.write(chunk)
            buf.seek(0)
            img = Image.open(buf)
            img.load()
            return img.convert("RGB")
    except Exception:
        return None


def fetch_wikipedia_image(query: str, timeout: float = 5.0) -> Image.Image | None:
    """備援圖源：透過中文/英文 Wikipedia API 取得詞條主圖（穩定免金鑰）"""
    for lang in ("zh", "en"):
        try:
            resp = requests.get(
                f"https://{lang}.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "generator": "search",
                    "gsrsearch": query,
                    "gsrlimit": 3,
                    "prop": "pageimages",
                    "pithumbsize": 480,
                    "format": "json",
                },
                headers=_HTTP_HEADERS,
                timeout=timeout,
            )
            resp.raise_for_status()
            pages = resp.json().get("query", {}).get("pages", {})
            for page in pages.values():
                thumb = page.get("thumbnail", {}).get("source", "")
                img = _download_image_bytes(thumb, timeout=timeout)
                if img is not None:
                    return img
        except Exception:
            continue
    return None


def fetch_web_image(query: str, timeout: float = 5.0) -> tuple[Image.Image | None, str]:
    """雙層網路找圖：優先 SearXNG 圖片搜尋，失敗自動降級至 Wikipedia 圖片 API"""
    # 1. 嘗試本機 SearXNG 圖片搜尋
    try:
        resp = requests.get(
            f"{SEARXNG_URL}/search",
            params={"q": query, "categories": "images", "format": "json"},
            timeout=timeout,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
        for item in results[:8]:
            # 優先抓 thumbnail_src（體積小、較少防盜鏈），再抓 img_src
            for key in ("thumbnail_src", "img_src"):
                img = _download_image_bytes(item.get(key, ""), timeout=timeout)
                if img is not None:
                    return img, "網路搜尋"
    except Exception:
        pass

    # 2. 自動備援：Wikipedia 圖片 API
    wiki_img = fetch_wikipedia_image(query, timeout=timeout)
    if wiki_img is not None:
        return wiki_img, "維基百科圖庫"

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
    except Exception:
        return None


def get_image_for_display(
    query: str, source_mode: str = "auto", width: int = 240, height: int = 320
) -> tuple[Image.Image | None, str]:
    """統一入口：依 source_mode ('local'|'web'|'auto') 取得並回傳可直接丟給 disp.image() 的畫面"""
    if source_mode in ("local", "auto"):
        local_path = find_local_image(query)
        if local_path is not None:
            try:
                with Image.open(local_path) as raw:
                    return render_image_frame(raw, width, height), f"本地相簿（{local_path.name}）"
            except Exception:
                pass
        if source_mode == "local":
            return None, ""

    if source_mode in ("web", "auto"):
        web_img, web_src = fetch_web_image(query)
        if web_img is not None:
            return render_image_frame(web_img, width, height), web_src

    return None, ""


if __name__ == "__main__":
    import sys
    os.makedirs("images", exist_ok=True)
    os.makedirs("logs/image_preview", exist_ok=True)
    q = sys.argv[1] if len(sys.argv) > 1 else "玉山"
    img, src = get_image_for_display(q, source_mode="auto", width=240, height=320)
    if img:
        out = "logs/image_preview/test_result.png"
        img.save(out)
        print(f"✅ 找圖成功！關鍵字: {q!r} | 來源: {src} | 預覽圖: {out}")
    else:
        print(f"❌ 找不到「{q}」的圖片，請檢查網路連線。")
