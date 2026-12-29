"""
===========================================================================
 檔案名稱: emotion_display.py
 Author: Dr. Liu
 用途: AiStation Local Pro 專業精緻向量情緒表情引擎 (ST7789 2x 超取樣反鋸齒)
 獨立測試:
   uv run python emotion_display.py
===========================================================================
"""

from __future__ import annotations

import math
import time
from PIL import Image, ImageDraw

# 情緒關鍵詞規則（按優先級排序：先判特殊情緒，再判一般讚美/不滿）
EMOTION_RULES = [
    ("LOVE", ("愛你", "最喜歡你", "超愛", "有你真好", "神隊友", "太貼心", "感動", "暖心")),
    ("SHY", ("好可愛", "真可愛", "你是天才", "太強了吧", "崇拜", "害羞", "難為情", "別誇了", "過獎")),
    ("ANGRY", ("閉嘴", "吵死了", "爛透了", "氣死", "生氣", "滾", "煩死了", "搞什麼鬼", "白癡")),
    ("SORRY", ("答錯了", "講錯了", "搞錯", "不對", "好笨", "真笨", "不太行", "失望", "不高興", "難過", "抱歉")),
    ("SURPRISED", ("真的假的", "天啊", "太扯", "嚇我一跳", "居然", "哇塞", "好誇張", "不可思議")),
    ("PROUD", ("搞定", "沒問題", "小意思", "交給我", "完美達成")),
    ("HAPPY", ("好棒", "真棒", "太厲害", "很厲害", "好聰明", "真聰明", "優秀", "讚", "做得好", "謝謝", "感謝", "辛苦了", "開心")),
]

# 各情緒專屬霓虹配色 (主色, 副光暈, 腮紅/點綴)
PALETTE = {
    "WELCOME":   ((0, 245, 212),  (0, 187, 249),  (144, 224, 239)),
    "SLEEPY":    ((138, 162, 255), (180, 160, 255), (110, 130, 210)),
    "HAPPY":     ((0, 240, 255),  (255, 209, 102), (255, 117, 151)),
    "SHY":       ((255, 145, 180), (255, 180, 205), (255, 90, 140)),
    "LOVE":      ((255, 59, 127),  (255, 130, 175), (255, 100, 150)),
    "SORRY":     ((78, 168, 222),  (130, 200, 255), (100, 190, 255)),
    "ANGRY":     ((255, 77, 77),   (255, 140, 66),  (255, 50, 50)),
    "PROUD":     ((46, 196, 182),  (180, 255, 240), (255, 215, 100)),
    "SURPRISED": ((199, 125, 255), (230, 190, 255), (255, 230, 120)),
}

BG_COLOR = (10, 14, 23)


def detect_emotion(user_text: str, reply_text: str = ""):
    """零延遲情緒判讀：命中回傳情緒代碼，無明顯情緒則回傳 None 維持文字卡片"""
    t = (user_text or "").strip()
    if not t:
        return None
    for emo, keywords in EMOTION_RULES:
        if any(k in t for k in keywords):
            return emo
    return None


def _draw_heart(draw: ImageDraw.ImageDraw, cx: float, cy: float, size: float, fill):
    """繪製平滑向量愛心"""
    pts = []
    for deg in range(0, 360, 6):
        rad = math.radians(deg)
        x = 16 * (math.sin(rad) ** 3)
        y = -(13 * math.cos(rad) - 5 * math.cos(2 * rad) - 2 * math.cos(3 * rad) - math.cos(4 * rad))
        pts.append((cx + x * size / 16.0, cy + y * size / 16.0))
    draw.polygon(pts, fill=fill)


def _draw_sparkle(draw: ImageDraw.ImageDraw, cx: float, cy: float, r: float, fill):
    """繪製精緻四角星芒"""
    inner = r * 0.28
    pts = [
        (cx, cy - r), (cx + inner, cy - inner),
        (cx + r, cy), (cx + inner, cy + inner),
        (cx, cy + r), (cx - inner, cy + inner),
        (cx - r, cy), (cx - inner, cy - inner),
    ]
    draw.polygon(pts, fill=fill)


def render_emotion_frame(emotion: str, width: int = 240, height: int = 320, phase: float = None) -> Image.Image:
    """以 2x 超取樣繪製高精緻度動態向量表情，回傳符合 ST7789 尺寸的 RGB Image"""
    emo = emotion if emotion in PALETTE else "HAPPY"
    t = time.time() if phase is None else phase
    primary, secondary, accent = PALETTE[emo]

    # 2x 超取樣畫布消除鋸齒
    S = 2
    W, H = width * S, height * S
    img = Image.new("RGB", (W, H), BG_COLOR)
    draw = ImageDraw.Draw(img)

    # 呼吸微浮動與基礎幾何比例
    bob = math.sin(t * 3.2) * (6 if emo != "ANGRY" else 2)
    shake = math.sin(t * 28.0) * 6 if emo == "ANGRY" else (math.sin(t * 14.0) * 3 if emo == "SORRY" else 0)
    cx = W / 2.0 + shake
    cy = H * 0.46 + bob
    eye_dx = min(W, H) * 0.24
    eye_r = min(W, H) * 0.13

    # 1. 背景微光邊框（呼吸感）
    border_alpha = 0.55 + 0.45 * math.sin(t * 2.5)
    b_col = tuple(int(c * 0.35 * border_alpha) for c in primary)
    draw.rounded_rectangle([14, 14, W - 14, H - 14], radius=36, outline=b_col, width=4)

    # 2. 依情緒繪製雙眼與精緻表情元素
    lx, rx = cx - eye_dx, cx + eye_dx

    if emo == "HAPPY":
        # 彎月笑眼 (^ ^)
        for ex in (lx, rx):
            box = [ex - eye_r, cy - eye_r * 0.7, ex + eye_r, cy + eye_r * 0.9]
            draw.arc(box, start=195, end=345, fill=primary, width=16)
        # 雙頰柔光腮紅
        for ex in (lx - 14, rx + 14):
            draw.ellipse([ex - 26, cy + eye_r * 0.45, ex + 26, cy + eye_r * 0.85], fill=(80, 32, 48))
        # 微笑小嘴
        draw.arc([cx - 34, cy + eye_r * 0.55, cx + 34, cy + eye_r * 1.25], start=15, end=165, fill=secondary, width=10)
        # 飄動雙星芒
        sp_r = 16 + 6 * math.sin(t * 5.0)
        _draw_sparkle(draw, lx - eye_r * 1.15, cy - eye_r * 0.95, sp_r, secondary)
        _draw_sparkle(draw, rx + eye_r * 1.1, cy - eye_r * 0.75, sp_r * 0.75, primary)

    elif emo == "SHY":
        # 柔和大圓眼＋微垂上眼瞼（難為情）
        for ex in (lx, rx):
            draw.ellipse([ex - eye_r * 0.82, cy - eye_r * 0.7, ex + eye_r * 0.82, cy + eye_r * 0.85], fill=primary)
            draw.ellipse([ex - eye_r * 0.3, cy - eye_r * 0.35, ex + eye_r * 0.15, cy + eye_r * 0.1], fill=(255, 255, 255))
            # 微微斜蓋上眼皮
            draw.rectangle([ex - eye_r, cy - eye_r, ex + eye_r, cy - eye_r * 0.25], fill=BG_COLOR)
        # 三道斜線腮紅 (///)
        for ex in (lx - 18, rx + 18):
            for k in (-16, 0, 16):
                draw.line([ex + k - 8, cy + eye_r * 0.95, ex + k + 8, cy + eye_r * 0.55], fill=accent, width=7)
        # 害羞波浪小嘴 (w)
        draw.arc([cx - 26, cy + eye_r * 0.75, cx + 2, cy + eye_r * 1.15], start=15, end=170, fill=secondary, width=8)
        draw.arc([cx - 2, cy + eye_r * 0.75, cx + 26, cy + eye_r * 1.15], start=10, end=165, fill=secondary, width=8)
        # 右額滑動小汗珠
        drop_y = cy - eye_r * 1.1 + ((t * 24) % 26)
        dx = rx + eye_r * 1.15
        draw.polygon([(dx, drop_y - 18), (dx - 11, drop_y + 4), (dx + 11, drop_y + 4)], fill=(120, 210, 255))
        draw.ellipse([dx - 11, drop_y - 6, dx + 11, drop_y + 16], fill=(120, 210, 255))

    elif emo == "LOVE":
        # 脈動愛心眼
        pulse = 1.0 + 0.12 * math.sin(t * 6.5)
        for ex in (lx, rx):
            _draw_heart(draw, ex, cy, eye_r * 1.05 * pulse, primary)
            _draw_heart(draw, ex - 8, cy - 8, eye_r * 0.35 * pulse, (255, 210, 225))
        draw.arc([cx - 32, cy + eye_r * 0.7, cx + 32, cy + eye_r * 1.3], start=15, end=165, fill=secondary, width=10)

    elif emo == "SORRY":
        # 委屈水汪汪垂眼
        for ex, side in ((lx, -1), (rx, 1)):
            draw.ellipse([ex - eye_r * 0.85, cy - eye_r * 0.65, ex + eye_r * 0.85, cy + eye_r * 0.9], fill=primary)
            # 眼底高光淚水
            draw.arc([ex - eye_r * 0.65, cy + eye_r * 0.1, ex + eye_r * 0.65, cy + eye_r * 0.78], start=20, end=160, fill=(220, 245, 255), width=8)
            draw.ellipse([ex - eye_r * 0.35, cy - eye_r * 0.3, ex + eye_r * 0.05, cy + eye_r * 0.1], fill=(255, 255, 255))
            # 八字垂眉
            draw.line([ex - side * eye_r * 0.9, cy - eye_r * 1.15, ex + side * eye_r * 0.8, cy - eye_r * 0.7], fill=secondary, width=10)
        # 委屈下彎嘴
        draw.arc([cx - 28, cy + eye_r * 1.0, cx + 28, cy + eye_r * 1.45], start=200, end=340, fill=secondary, width=9)

    elif emo == "ANGRY":
        # 銳利倒八字發光眼
        for ex, side in ((lx, -1), (rx, 1)):
            draw.rounded_rectangle([ex - eye_r * 0.9, cy - eye_r * 0.7, ex + eye_r * 0.9, cy + eye_r * 0.7], radius=24, fill=primary)
            # 斜切眉毛遮罩形成怒眼
            poly = [
                (ex - eye_r * 1.1, cy - eye_r * 1.1),
                (ex + eye_r * 1.1, cy - eye_r * 1.1),
                (ex + side * eye_r * 1.1, cy - eye_r * 0.75),
                (ex - side * eye_r * 1.1, cy + eye_r * 0.1),
            ]
            draw.polygon(poly, fill=BG_COLOR)
        # 嚴肅抿嘴
        draw.line([cx - 34, cy + eye_r * 1.05, cx + 34, cy + eye_r * 1.05], fill=secondary, width=10)

    elif emo == "PROUD":
        # 自信半瞇笑眼
        for ex in (lx, rx):
            draw.arc([ex - eye_r, cy - eye_r * 0.35, ex + eye_r, cy + eye_r * 0.95], start=195, end=345, fill=primary, width=15)
        draw.arc([cx - 26, cy + eye_r * 0.55, cx + 38, cy + eye_r * 1.2], start=10, end=145, fill=secondary, width=10)
        _draw_sparkle(draw, rx + eye_r * 1.05, cy - eye_r * 0.85, 22 + 5 * math.sin(t * 6), accent)

    elif emo == "WELCOME":
        el = (t % 5.0) if t > 1e6 else max(0.0, t)
        ring_r = min(W, H) * 0.42
        ang = el * 180.0
        ring_col = (0, 220, 180) if el >= 0.8 else secondary
        draw.arc([cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r], start=ang, end=ang + 110, fill=ring_col, width=6)
        draw.arc([cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r], start=ang + 180, end=ang + 290, fill=ring_col, width=6)

        if el < 0.6:
            open_ratio = max(0.08, el / 0.6)
            ry = eye_r * 0.85 * open_ratio
            for ex in (lx, rx):
                draw.rounded_rectangle([ex - eye_r * 0.9, cy - ry, ex + eye_r * 0.9, cy + ry], radius=24, fill=primary)
        elif el < 1.4:
            for ex in (lx, rx):
                draw.ellipse([ex - eye_r * 0.88, cy - eye_r * 0.88, ex + eye_r * 0.88, cy + eye_r * 0.88], fill=primary)
                draw.ellipse([ex - eye_r * 0.35, cy - eye_r * 0.4, ex + eye_r * 0.1, cy + eye_r * 0.05], fill=(255, 255, 255))
            draw.arc([cx - 26, cy + eye_r * 0.65, cx + 26, cy + eye_r * 1.15], start=20, end=160, fill=accent, width=9)
        else:
            for ex in (lx, rx):
                draw.arc([ex - eye_r, cy - eye_r * 0.65, ex + eye_r, cy + eye_r * 0.9], start=195, end=345, fill=primary, width=16)
            draw.arc([cx - 32, cy + eye_r * 0.55, cx + 32, cy + eye_r * 1.2], start=15, end=165, fill=accent, width=10)
            sp = 15 + 5 * math.sin(el * 5.5)
            _draw_sparkle(draw, lx - eye_r * 1.05, cy - eye_r * 0.85, sp, accent)
            _draw_sparkle(draw, rx + eye_r * 1.05, cy - eye_r * 0.75, sp * 0.8, primary)

    elif emo == "SLEEPY":
        el = (t % 2.2) if t > 1e6 else min(2.0, max(0.0, t))
        fade = 1.0 if el < 1.7 else max(0.15, 1.0 - ((el - 1.7) / 0.3) * 0.85)
        p_col = tuple(int(c * fade) for c in primary)
        s_col = tuple(int(c * fade) for c in secondary)
        a_col = tuple(int(c * fade) for c in accent)

        if el < 1.1:
            yawn = math.sin((el / 1.1) * math.pi)
            squint = 0.25 * yawn
            for ex in (lx, rx):
                draw.ellipse([ex - eye_r * 0.85, cy - eye_r * 0.75, ex + eye_r * 0.85, cy + eye_r * 0.75], fill=p_col)
                lid_y = cy - eye_r * (0.15 - squint)
                draw.rectangle([ex - eye_r, cy - eye_r, ex + eye_r, lid_y], fill=BG_COLOR)
                draw.line([ex - eye_r * 0.85, lid_y, ex + eye_r * 0.85, lid_y], fill=s_col, width=7)
            m_rx = 16 + 18 * yawn
            m_ry = 8 + 30 * yawn
            draw.ellipse([cx - m_rx, cy + eye_r * 0.85 - m_ry * 0.3, cx + m_rx, cy + eye_r * 0.85 + m_ry * 1.1],
                         fill=(45, 35, 70), outline=s_col, width=8)
        else:
            close_p = min(1.0, (el - 1.1) / 0.5)
            if close_p < 0.75:
                ry = eye_r * 0.55 * (1.0 - close_p)
                for ex in (lx, rx):
                    draw.rounded_rectangle([ex - eye_r * 0.85, cy - ry, ex + eye_r * 0.85, cy + ry], radius=18, fill=p_col)
            else:
                for ex in (lx, rx):
                    draw.arc([ex - eye_r * 0.85, cy - eye_r * 0.25, ex + eye_r * 0.85, cy + eye_r * 0.55],
                             start=15, end=165, fill=p_col, width=12)
            draw.arc([cx - 18, cy + eye_r * 0.85, cx + 18, cy + eye_r * 1.15], start=20, end=160, fill=a_col, width=7)
            z_y = cy - eye_r * 1.0 - (el - 1.1) * 38
            zx, zs = rx + eye_r * 0.85, 16
            draw.line([(zx - zs, z_y - zs), (zx + zs, z_y - zs), (zx - zs, z_y + zs), (zx + zs, z_y + zs)], fill=s_col, width=6)

    elif emo == "SURPRISED":
        # 睜大雙眼含雙重高光
        for ex in (lx, rx):
            draw.ellipse([ex - eye_r * 0.95, cy - eye_r * 1.05, ex + eye_r * 0.95, cy + eye_r * 1.05], fill=primary)
            draw.ellipse([ex - eye_r * 0.42, cy - eye_r * 0.45, ex + eye_r * 0.08, cy + eye_r * 0.05], fill=(255, 255, 255))
            draw.ellipse([ex + eye_r * 0.15, cy + eye_r * 0.2, ex + eye_r * 0.4, cy + eye_r * 0.45], fill=(255, 255, 255))
        # O 型驚訝小嘴
        draw.ellipse([cx - 20, cy + eye_r * 1.05, cx + 20, cy + eye_r * 1.5], outline=secondary, width=9)

    # 3. 底部極簡光條（與聲波/狀態呼應，取代文字）
    bar_w = int(W * (0.28 + 0.06 * math.sin(t * 4.0)))
    bar_y = int(H * 0.86)
    draw.rounded_rectangle([W // 2 - bar_w // 2, bar_y, W // 2 + bar_w // 2, bar_y + 10], radius=5, fill=primary)

    return img.resize((width, height), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    import os
    os.makedirs("logs/emotion_preview", exist_ok=True)
    for emo in PALETTE:
        frame = render_emotion_frame(emo, width=240, height=320, phase=0.5)
        out = f"logs/emotion_preview/{emo.lower()}.png"
        frame.save(out)
    print(f"✅ 已生成 {len(PALETTE)} 種 240x320 超取樣表情預覽圖於 logs/emotion_preview/")
    for sample in ("你好棒喔", "你好可愛喔", "答錯了啦", "吵死了", "真的假的"):
        print(f"  測試語句: {sample!r} -> {detect_emotion(sample)}")
