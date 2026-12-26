"""
===========================================================================
 檔案名稱: sherpa_voice.py
 Author: Dr. Liu
 用途: AiStation Local Pro 專屬 sherpa-onnx 本地喚醒詞 (KWS) + SenseVoice 離線辨識
===========================================================================
"""

import os
import threading
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SHERPA_DIR = os.path.join(BASE_DIR, "models", "sherpa")

KWS_DIR = os.environ.get(
    "SHERPA_KWS_DIR",
    os.path.join(SHERPA_DIR, "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"),
).strip()
KWS_KEYWORDS_FILE = os.environ.get(
    "SHERPA_KEYWORDS_FILE",
    os.path.join(SHERPA_DIR, "keywords.txt"),
).strip()
KWS_SCORE = float(os.environ.get("SHERPA_KWS_SCORE", "1.5"))
KWS_THRESHOLD = float(os.environ.get("SHERPA_KWS_THRESHOLD", "0.25"))

ASR_DIR = os.environ.get(
    "SHERPA_ASR_DIR",
    os.path.join(SHERPA_DIR, "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"),
).strip()

try:
    import sherpa_onnx
    HAS_SHERPA = True
except ImportError:
    sherpa_onnx = None
    HAS_SHERPA = False

_kws_lock = threading.Lock()
_kws_spotter = None
_kws_stream = None

_asr_lock = threading.Lock()
_asr_recognizer = None


def init_kws() -> bool:
    global _kws_spotter, _kws_stream
    if not HAS_SHERPA:
        return False
    tokens = os.path.join(KWS_DIR, "tokens.txt")
    encoder = os.path.join(KWS_DIR, "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx")
    decoder = os.path.join(KWS_DIR, "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx")
    joiner = os.path.join(KWS_DIR, "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx")
    if not all(os.path.exists(p) for p in (tokens, encoder, decoder, joiner, KWS_KEYWORDS_FILE)):
        return False

    with _kws_lock:
        if _kws_spotter is None:
            _kws_spotter = sherpa_onnx.KeywordSpotter(
                tokens=tokens,
                encoder=encoder,
                decoder=decoder,
                joiner=joiner,
                num_threads=2,
                keywords_file=KWS_KEYWORDS_FILE,
                keywords_score=KWS_SCORE,
                keywords_threshold=KWS_THRESHOLD,
                provider="cpu",
            )
            _kws_stream = _kws_spotter.create_stream()
    return True


def feed_kws_16k(samples_16k: np.ndarray) -> str:
    if _kws_spotter is None or _kws_stream is None:
        return ""
    peak = float(np.max(np.abs(samples_16k))) if len(samples_16k) else 0.0
    if peak > 1e-5:
        gain = min(25.0, 0.45 / peak)
        audio = np.clip(samples_16k * gain, -1.0, 1.0).astype(np.float32)
    else:
        audio = samples_16k.astype(np.float32)

    with _kws_lock:
        _kws_stream.accept_waveform(16000, audio)
        while _kws_spotter.is_ready(_kws_stream):
            _kws_spotter.decode_stream(_kws_stream)
        result = _kws_spotter.get_result(_kws_stream).strip()
        if result:
            _kws_spotter.reset_stream(_kws_stream)
            return result
    return ""


def reset_kws():
    if _kws_spotter is not None and _kws_stream is not None:
        with _kws_lock:
            _kws_spotter.reset_stream(_kws_stream)


def init_sensevoice() -> bool:
    global _asr_recognizer
    if not HAS_SHERPA:
        return False
    model = os.path.join(ASR_DIR, "model.int8.onnx")
    tokens = os.path.join(ASR_DIR, "tokens.txt")
    if not (os.path.exists(model) and os.path.exists(tokens)):
        return False

    with _asr_lock:
        if _asr_recognizer is None:
            _asr_recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=model,
                tokens=tokens,
                num_threads=3,
                use_itn=True,
                language="zh",
                provider="cpu",
            )
    return True


def transcribe_sensevoice(audio_float_48k: np.ndarray) -> str:
    if _asr_recognizer is None and not init_sensevoice():
        return ""
    audio_16k = np.ascontiguousarray(audio_float_48k[::3], dtype=np.float32)
    with _asr_lock:
        s = _asr_recognizer.create_stream()
        s.accept_waveform(16000, audio_16k)
        _asr_recognizer.decode_stream(s)
        return (s.result.text or "").strip()


if __name__ == "__main__":
    import time
    print(f"HAS_SHERPA={HAS_SHERPA}")
    print(f"KWS 初始化: {'成功' if init_kws() else '失敗 (請確認模型與 keywords.txt 路徑)'}")
    print(f"SenseVoice 初始化: {'成功' if init_sensevoice() else '失敗 (請確認模型路徑)'}")
    if _asr_recognizer is not None:
        t0 = time.time()
        res = transcribe_sensevoice(np.zeros(48000, dtype=np.float32))
        print(f"SenseVoice 推論測試耗時: {(time.time() - t0)*1000:.1f} ms | 輸出: '{res}'")
