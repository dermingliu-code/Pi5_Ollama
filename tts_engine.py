"""
===========================================================================
 檔案名稱: tts_engine.py
 Author: Dr. Liu
 用途: AiStation Local Pro 極速串流 TTS 引擎 (臺灣清晰明亮女聲 + 零子程序解碼)
 獨立測試:
   uv run python tts_engine.py
===========================================================================
"""

import os
import re
import time
import asyncio
import threading
import subprocess
import numpy as np

EDGE_VOICE = os.environ.get("EDGE_TTS_VOICE", "zh-TW-HsiaoChenNeural").strip()
EDGE_RATE = os.environ.get("EDGE_TTS_RATE", "+6%").strip()
EDGE_PITCH = os.environ.get("EDGE_TTS_PITCH", "+2Hz").strip()
EDGE_TIMEOUT = float(os.environ.get("EDGE_TTS_TIMEOUT", "3.0"))
DAC_WAKE_PAD_SEC = float(os.environ.get("TTS_DAC_WAKE_PAD_SEC", "0.40"))

try:
    import edge_tts
    HAS_EDGE = True
except ImportError:
    edge_tts = None
    HAS_EDGE = False

try:
    import miniaudio
    HAS_MINIAUDIO = True
except ImportError:
    miniaudio = None
    HAS_MINIAUDIO = False

# 背景常駐單一 asyncio 事件迴圈，消除每次合成重建迴圈的開銷
_loop = asyncio.new_event_loop()
_loop_thread = threading.Thread(target=_loop.run_forever, name="TTSAsyncLoop", daemon=True)
_loop_thread.start()


def normalize_for_tts(text: str) -> str:
    """口語正規化：修正符號、時間、溫濕度與多餘空白，消除錯誤斷句"""
    t = (text or "").strip()
    if not t:
        return ""
    # 移除 Markdown 與無意義符號
    t = re.sub(r"[#*`_~>\[\]]+", "", t)
    # 時間格式 17:30 -> 17點30分
    t = re.sub(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)", r"\1點\2分", t)
    # 溫濕度與單位自然口語化
    t = t.replace("°C", "度").replace("℃", "度").replace("%", "百分比")
    t = t.replace("PM2.5", "PM二點五").replace("AQI", "空氣品質指標")
    # 移除中文字之間的異常空白（避免 TTS 誤判停頓）
    t = re.sub(r"([\u4e00-\u9fff])\s+([\u4e00-\u9fff])", r"\1\2", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def split_sentences(text: str) -> list:
    """智慧串流切句：首句精簡以壓低首字延遲 (<1s)，後續保持自然語氣"""
    clean = normalize_for_tts(text)
    if not clean:
        return []
    if len(clean) <= 18:
        return [clean]

    raw_parts = re.split(r"([。！？；!?])", clean)
    merged = []
    for i in range(0, len(raw_parts), 2):
        seg = raw_parts[i].strip()
        punct = raw_parts[i + 1] if i + 1 < len(raw_parts) else ""
        if seg:
            merged.append(seg + punct)

    # 若第一句仍超過 22 字且內含逗號，提前切出前半句搶先播音
    if merged and len(merged[0]) > 22 and "，" in merged[0]:
        idx = merged[0].find("，", 8)
        if 8 <= idx <= 22:
            first_a = merged[0][:idx + 1]
            first_b = merged[0][idx + 1:].strip()
            merged = [first_a] + ([first_b] if first_b else []) + merged[1:]

    # 合併過短碎片（< 5 字）避免語氣斷裂
    final = []
    for s in merged:
        if final and len(s) < 5:
            final[-1] += s
        else:
            final.append(s)
    return final or [clean]


async def _collect_mp3_async(text: str) -> bytes:
    comm = edge_tts.Communicate(text, voice=EDGE_VOICE, rate=EDGE_RATE, pitch=EDGE_PITCH)
    chunks = []
    async for chunk in comm.stream():
        if chunk.get("type") == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


def decode_mp3_to_f32_48k(mp3_bytes: bytes):
    """優先使用 miniaudio 在 RAM 中 3ms 解碼為 48kHz float32 PCM，無則退回 ffmpeg"""
    if not mp3_bytes:
        return None
    if HAS_MINIAUDIO:
        try:
            decoded = miniaudio.decode(
                mp3_bytes,
                output_format=miniaudio.SampleFormat.FLOAT32,
                nchannels=1,
                sample_rate=48000,
            )
            samples = np.asarray(decoded.samples, dtype=np.float32)
            if DAC_WAKE_PAD_SEC > 0:
                pad = np.zeros(int(48000 * DAC_WAKE_PAD_SEC), dtype=np.float32)
                samples = np.concatenate((pad, samples))
            return samples.tobytes()
        except Exception:
            pass
    try:
        p = subprocess.Popen(
            ["ffmpeg", "-probesize", "32", "-analyzeduration", "0", "-i", "pipe:0",
             "-f", "f32le", "-ar", "48000", "-ac", "1", "pipe:1"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )
        pcm_raw, _ = p.communicate(input=mp3_bytes, timeout=3.5)
        return pcm_raw or None
    except Exception:
        return None


def synthesize_edge_pcm(text: str):
    """透過常駐事件迴圈合成臺灣清晰明亮女聲並直接轉為 48kHz f32le PCM bytes"""
    if not HAS_EDGE:
        return None
    clean = normalize_for_tts(text)
    if not clean:
        return None
    try:
        fut = asyncio.run_coroutine_threadsafe(_collect_mp3_async(clean), _loop)
        mp3_bytes = fut.result(timeout=EDGE_TIMEOUT)
        return decode_mp3_to_f32_48k(mp3_bytes)
    except Exception:
        return None


if __name__ == "__main__":
    sample = "台北內湖目前晴朗，氣溫24.5°C，濕度58%，現在時間17:30，系統運作一切正常。"
    segs = split_sentences(sample)
    print(f"語音設定: {EDGE_VOICE} | rate={EDGE_RATE} | pitch={EDGE_PITCH} | miniaudio={HAS_MINIAUDIO}")
    print(f"切句結果 ({len(segs)} 段): {segs}")
    t0 = time.time()
    pcm = synthesize_edge_pcm(segs[0])
    dt = (time.time() - t0) * 1000
    print(f"首句合成＋解碼耗時: {dt:.1f} ms | PCM bytes: {len(pcm) if pcm else 0}")
