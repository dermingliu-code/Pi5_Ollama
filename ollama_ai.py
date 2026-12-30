"""
===========================================================================
 專案名稱: AiStation Local Pro (100% 地端 Ollama 智慧語音 AI 系統)
 檔案名稱: ollama_ai.py
 版本: V2.10 (臺灣自然語氣切句 + 內嵌式加速 Edge-TTS + 靜音裁切 + KV-Cache + FastSearch)

 ▍硬體接線配置 (Pi 5B 8GB — 沿用既定 BCM 腳位):
 [ ST7789 TFT ] BLK=D12, CS=D17, DC=D24, RES=D22, SDA=MOSI(D10), SCL=SCLK(D11)
 [ LED 指示燈 ] 綠燈(解鎖)=D6, 紅燈(警告/系統)=D26, 藍燈(AI/語音)=D27
 [ 被動蜂鳴器 ] PWM 控制=D13
 [ 麥克風輸入 ] INMP441 (I2S)
 [ 喇叭輸出端 ] USB DAC (獨立供電防休眠假死)
 [ 視覺攝影機 ] IMX500 (Picamera2)

 ▍喚醒詞 (統一路由：先執行本地硬體/面板控制，否則交由地端 Ollama 對話):
   老法師 / Hey AI / 嘿 AI / Hey 賈維斯 / 嘿賈維斯 / Hey Jarvis / 賈維斯

 ▍錯誤日誌與快照:
   logs/ollama_ai.log (單檔上限 2MB，自動輪替保留 5 份)
   snapshots/         (語音「現場畫面 / 拍照」自動存檔並同步推播 Telegram)

 ▍終端機快捷鍵 (相容 tmux):
   [空白] 系統與環境簡報   [V] 強制錄音測試(3.5s)  [C/S] 停止響鈴或取消等待提問
   [+ / -] 人臉門檻微調    [[ / ]] 麥克風收音門檻微調   [Q] 安全動畫關機
===========================================================================
"""

import os
import sys
import glob
import time
import math
import shutil
import select
import signal
import shlex
import asyncio
import logging
import traceback
import threading
import subprocess
import queue
import json
import hashlib
import random
import re
import urllib.request
from collections import deque, OrderedDict
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

# 處理環境變數 (優先載入 .env 隱藏檔)
_DOTENV_MISSING = False
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    _DOTENV_MISSING = True

# 選配 OpenCC（簡體／大陸詞彙 -> 臺灣繁體慣用語）
try:
    from opencc import OpenCC
    _opencc_s2twp = OpenCC("s2twp")
except ImportError:
    _opencc_s2twp = None

# 選配內嵌式 edge_tts（免開 CLI 子程序，降低每句啟動延遲）
try:
    import edge_tts
    HAS_EDGE_TTS_LIB = True
except ImportError:
    edge_tts = None
    HAS_EDGE_TTS_LIB = False

# 選配網路工具模組 (web_tools.py：台美股報價、新聞 RSS、網頁正文爬蟲、SearXNG)
try:
    import web_tools
    HAS_WEB_TOOLS = True
except ImportError:
    web_tools = None
    HAS_WEB_TOOLS = False

# 選配 WebRTC VAD（人聲活動偵測，過濾鍵盤/環境雜音）
USE_WEBRTC_VAD = os.environ.get("USE_WEBRTC_VAD", "true").lower() in ("1", "true", "yes", "on")
WEBRTC_VAD_MODE = max(0, min(3, int(os.environ.get("WEBRTC_VAD_MODE", "2"))))
try:
    import webrtcvad
    _webrtc_vad = webrtcvad.Vad(WEBRTC_VAD_MODE)
    HAS_WEBRTC_VAD = True
except ImportError:
    _webrtc_vad = None
    HAS_WEBRTC_VAD = False

# 蜂鳴器日常 UI 提示音開關（設為 false 可關閉喚醒/思考/操作嗶聲，保留鬧鐘與計時器響鈴）
BUZZER_UI_BEEP = os.environ.get("BUZZER_UI_BEEP", "true").lower() in ("1", "true", "yes", "on")

# 選配 sherpa-onnx 本地喚醒詞 (KWS) 與 SenseVoice 離線辨識
USE_SHERPA_KWS = os.environ.get("USE_SHERPA_KWS", "true").lower() in ("1", "true", "yes", "on")
try:
    import sherpa_voice
    HAS_SHERPA_VOICE = sherpa_voice.HAS_SHERPA
except ImportError:
    sherpa_voice = None
    HAS_SHERPA_VOICE = False

# 選配輕量級學習與個人知識庫引擎 (memory_engine.py)
try:
    import memory_engine
    HAS_MEMORY_ENGINE = True
except ImportError:
    memory_engine = None
    HAS_MEMORY_ENGINE = False

# 選配極速串流女聲 TTS 引擎 (tts_engine.py)
try:
    import tts_engine
    HAS_TTS_ENGINE = True
except ImportError:
    tts_engine = None
    HAS_TTS_ENGINE = False

# 選配極速結構化 API (fast_apis.py) 與語音打斷 (Barge-in) 控制
try:
    import fast_apis
    HAS_FAST_APIS = True
except ImportError:
    fast_apis = None
    HAS_FAST_APIS = False

# 選配動態向量情緒表情引擎 (emotion_display.py)
try:
    import emotion_display
    HAS_EMOTION_DISPLAY = True
except ImportError:
    emotion_display = None
    HAS_EMOTION_DISPLAY = False

# 選配本地與網路圖片搜尋顯示引擎 (image_viewer.py)
try:
    import image_viewer
    HAS_IMAGE_VIEWER = True
except ImportError:
    image_viewer = None
    HAS_IMAGE_VIEWER = False

BARGE_IN_ENABLED = os.environ.get("BARGE_IN_ENABLED", "true").lower() in ("1", "true", "yes", "on")
_tts_abort_event = threading.Event()
_kws_audio_q = queue.Queue(maxsize=30)


def to_tw_zh(text: str) -> str:
    clean = (text or "").replace("*", "").replace("#", "").replace("`", "").strip()
    return _opencc_s2twp.convert(clean) if (_opencc_s2twp and clean) else clean


# ================= 預編譯正規表示式（減少執行期重複編譯） =================
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
RE_THINK_BLOCK = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
RE_SENT_END = re.compile(r"[。！？\n；]")
RE_SENT_COMMA = re.compile(r"[，、]")
RE_VOL_NUM = re.compile(r"(\d+(?:\.\d+)?)")
RE_TIMER_SHORT = re.compile(r"(加|\+)\s*[0-9一二兩三四五六七八九十]+\s*分")
RE_TIMER_EXPR = re.compile(r"([0-9一二兩三四五六七八九十百]+)\s*(小時|分|秒)")
RE_ALARM_COLON = re.compile(r"(\d{1,2})\s*[:：]\s*(\d{1,2})")
RE_ALARM_ZH = re.compile(r"(早上|上午|下午|晚上)?\s*([0-9一二兩三四五六七八九十]+)\s*點\s*([0-9一二兩三四五六七八九十半]+)?")
RE_DIGITS = re.compile(r"\d+")
RE_FAST_SEARCH = re.compile(r"(?:幫我|請)?(?:上網)?(?:搜尋|搜索|查一下|查查看|查詢)(?:一下)?\s*(.+)")
RE_TRAFFIC_SEARCH = re.compile(r"(交通|路況|國道|高速公路|塞車|車流)")
RE_WEATHER_SEARCH = re.compile(r"(天氣|氣溫|下雨|降雨)")
RE_FACT_SEARCH = re.compile(r"(總統|首相|總理|市長|院長|現任|冠軍|誰是|是誰|介紹|2024|2025|2026|今年|去年)")
RE_LOCAL_HOST_QUERY = re.compile(r"(主機|樹莓派|pi\s*5|cpu|處理器|記憶體|ram|硬碟|磁碟|儲存空間|開機多久|運行時間|ip|負載|室內|房間|屋內|感測器|溫度計|濕度計)", re.IGNORECASE)

AGY_BLOCKED_REGEXES = [
    re.compile(pat, flags=re.IGNORECASE)
    for pat in (
        r"rm\s+-rf\s+/\s*$",
        r"rm\s+-rf\s+/\*",
        r"\bmkfs\b",
        r"\bdd\s+if=",
        r":\(\)\s*\{\s*:\|:&\s*\};:",
    )
]

# ================= 輪替式錯誤日誌與終端機排版 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")
SNAPSHOT_DIR = os.path.join(BASE_DIR, "snapshots")
LOG_FILE = os.environ.get("OLLAMA_AI_LOG_FILE", "").strip() or os.path.join(LOG_DIR, "ollama_ai.log")
LOG_LEVEL_NAME = os.environ.get("AISTATION_LOG_LEVEL", "INFO").strip().upper()


def strip_ansi(s: str) -> str:
    return ANSI_ESCAPE_RE.sub("", s or "")


def setup_file_logger(log_path: str):
    abs_path = os.path.abspath(log_path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    logger = logging.getLogger("OllamaAI")
    level = getattr(logging, LOG_LEVEL_NAME, logging.INFO)
    logger.setLevel(level)
    logger.propagate = False
    logger.handlers.clear()

    handler = RotatingFileHandler(
        abs_path,
        maxBytes=2 * 1024 * 1024,  # 2MB
        backupCount=5,
        encoding="utf-8",
    )
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(
        fmt="%(asctime)s [%(levelname)-7s] [%(threadName)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))
    logger.addHandler(handler)
    return logger


_file_logger = setup_file_logger(LOG_FILE)
_throttle_lock = threading.Lock()
_throttle_last_ts = {}


def _should_log(throttle_key, min_interval: float) -> bool:
    if not throttle_key or min_interval <= 0.0:
        return True
    now_ts = time.time()
    with _throttle_lock:
        last_ts = _throttle_last_ts.get(throttle_key, 0.0)
        if now_ts - last_ts < min_interval:
            return False
        _throttle_last_ts[throttle_key] = now_ts
        return True


class Log:
    CYAN, GREEN, YELLOW, MAGENTA, RED, BLUE, RESET, BOLD = (
        '\033[96m', '\033[92m', '\033[93m', '\033[95m',
        '\033[91m', '\033[94m', '\033[0m', '\033[1m'
    )

    @classmethod
    def time_str(cls):
        return datetime.now().strftime("%H:%M:%S")

    @classmethod
    def _print_console(cls, color, tag, msg):
        print(f"\r\033[K{color}[{cls.time_str()}][{tag:^6}]{cls.RESET} {msg}", flush=True)

    @classmethod
    def sys(cls, msg):
        cls._print_console(cls.CYAN, "SYS", msg)
        _file_logger.info("[SYS] %s", strip_ansi(str(msg)))

    @classmethod
    def ai(cls, msg):
        cls._print_console(cls.MAGENTA, "AI", msg)
        _file_logger.info("[AI] %s", strip_ansi(str(msg)))

    @classmethod
    def ok(cls, msg):
        cls._print_console(cls.GREEN, "OK", msg)
        _file_logger.info("[OK] %s", strip_ansi(str(msg)))

    @classmethod
    def warn(cls, msg, throttle_key=None, min_interval=0.0):
        if not _should_log(throttle_key, min_interval):
            return
        cls._print_console(cls.YELLOW, "WARN", msg)
        _file_logger.warning("%s", strip_ansi(str(msg)))

    @classmethod
    def error(cls, msg, throttle_key=None, min_interval=0.0):
        if not _should_log(throttle_key, min_interval):
            return
        cls._print_console(cls.RED, "ERROR", msg)
        _file_logger.error("%s", strip_ansi(str(msg)))

    @classmethod
    def exc(cls, msg, exc=None, throttle_key=None, min_interval=0.0, console=True):
        if not _should_log(throttle_key, min_interval):
            return
        clean_msg = strip_ansi(str(msg))
        if console:
            cls._print_console(cls.RED, "ERROR", clean_msg)
        if exc is not None:
            tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip()
        else:
            tb_text = traceback.format_exc().rstrip()
        if tb_text and tb_text != "NoneType: None":
            _file_logger.error("%s\n%s", clean_msg, tb_text)
        else:
            _file_logger.error("%s", clean_msg)

    @classmethod
    def file_warn(cls, msg, throttle_key=None, min_interval=0.0):
        if not _should_log(throttle_key, min_interval):
            return
        _file_logger.warning("%s", strip_ansi(str(msg)))


def install_global_excepthooks():
    def _handle_main_exception(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb)).rstrip()
        _file_logger.critical("主執行緒未捕獲異常:\n%s", tb_text)
        Log._print_console(Log.RED, "FATAL", f"{exc_value} (詳見 {LOG_FILE})")

    def _handle_thread_exception(args):
        if issubclass(args.exc_type, SystemExit):
            return
        t_name = args.thread.name if args.thread else "UnknownThread"
        tb_text = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)).rstrip()
        _file_logger.critical("背景執行緒 [%s] 未捕獲異常:\n%s", t_name, tb_text)
        Log._print_console(Log.RED, "ERROR", f"執行緒 [{t_name}] 異常: {args.exc_value} (詳見 {LOG_FILE})")

    sys.excepthook = _handle_main_exception
    if hasattr(threading, "excepthook"):
        threading.excepthook = _handle_thread_exception


install_global_excepthooks()
_file_logger.info("=" * 60)
_file_logger.info("AiStation Local Pro [ollama_ai.py V2.10] 啟動程序開始 | PID=%d | LOG=%s", os.getpid(), LOG_FILE)
if _DOTENV_MISSING:
    Log.warn("未安裝 python-dotenv，將讀取系統原生環境變數。")

# ================= 硬體與第三方套件匯入 =================
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2
try:
    cv2.setLogLevel(2)
except Exception:
    pass
import requests
import board
import digitalio
import pwmio
import numpy as np
import sounddevice as sd
from PIL import Image, ImageDraw, ImageFont
import adafruit_rgb_display.st7789 as st7789
from picamera2 import Picamera2

try:
    import termios
    import tty
except ImportError:
    pass

# Telegram 長連線 Session（復用 TLS 連線，減少輪詢延遲）
_tg_session = requests.Session()

# ================= 環境變數與地端 Ollama / 空品 / 離線語音設定 =================
TG_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TG_ALLOWED_CHAT_ID = os.environ.get("TELEGRAM_ALLOWED_CHAT_ID")

OLLAMA_URL = (os.environ.get("OLLAMA_URL") or os.environ.get("LOCAL_LLM_URL") or "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = (os.environ.get("OLLAMA_MODEL") or os.environ.get("LOCAL_LLM_MODEL") or "qwen2.5:3b").strip()
OLLAMA_MAX_TEMP = float(os.environ.get("OLLAMA_MAX_TEMP", os.environ.get("LOCAL_LLM_MAX_TEMP", "75.0")))
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", os.environ.get("LOCAL_LLM_NUM_CTX", "2048")))
OLLAMA_NUM_THREADS = max(1, int(os.environ.get("OLLAMA_NUM_THREADS", os.environ.get("LOCAL_LLM_NUM_THREADS", "4"))))
_raw_keep_alive = (os.environ.get("OLLAMA_KEEP_ALIVE") or os.environ.get("LOCAL_LLM_KEEP_ALIVE") or "-1").strip()
OLLAMA_KEEP_ALIVE = int(_raw_keep_alive) if re.fullmatch(r"-?\d+", _raw_keep_alive) else _raw_keep_alive
OLLAMA_READ_TIMEOUT = float(os.environ.get("OLLAMA_READ_TIMEOUT", os.environ.get("LOCAL_LLM_READ_TIMEOUT", "25.0")))
OLLAMA_MAX_REPLY_CHARS = int(os.environ.get("OLLAMA_MAX_REPLY_CHARS", "85"))
OLLAMA_HISTORY_TURNS = max(1, int(os.environ.get("OLLAMA_HISTORY_TURNS", "3")))
OLLAMA_STREAM_SPEAK = os.environ.get("OLLAMA_STREAM_SPEAK", "true").lower() in ("1", "true", "yes", "on")
OLLAMA_SEAMLESS_SPEAK = os.environ.get("OLLAMA_SEAMLESS_SPEAK", "true").lower() in ("1", "true", "yes", "on")
OLLAMA_ENABLE_WEB_TOOLS = os.environ.get("OLLAMA_ENABLE_WEB_TOOLS", "true").lower() in ("1", "true", "yes", "on")
OLLAMA_FAST_SEARCH = os.environ.get("OLLAMA_FAST_SEARCH", "true").lower() in ("1", "true", "yes", "on")

WEB_TOOL_HINTS = (
    "http://", "https://", "網址", "網頁", "上網", "查一下",
    "搜尋", "搜索", "查詢", "查查看",
    "交通", "路況", "國道", "高速公路", "塞車",
    "股價", "股票", "大盤", "加權指數", "新聞", "最新", "行情", "報價"
)

# 語音收音時間參數（黃金節奏平均值，可於 .env 微調）
VOICE_MAX_SEC = float(os.environ.get("VOICE_MAX_SEC", "5.2"))
VOICE_SILENCE_SEC = float(os.environ.get("VOICE_SILENCE_SEC", "0.9"))
VOICE_FORCE_RECORD_SEC = float(os.environ.get("VOICE_FORCE_RECORD_SEC", "3.5"))
VOICE_PRE_ROLL_FRAMES = 10
VOICE_MAX_CHUNKS = max(65, int(VOICE_MAX_SEC * 48000 / 2048) + VOICE_PRE_ROLL_FRAMES)
VOICE_SILENCE_FRAMES = max(13, int(VOICE_SILENCE_SEC * 48000 / 2048))
VOICE_FORCE_FRAMES = max(50, int(VOICE_FORCE_RECORD_SEC * 48000 / 2048))

# MOENV 環境部即時空品（無設定或失敗時自動降級 Open-Meteo）
MOENV_API_KEY = os.environ.get("MOENV_API_KEY", "").strip()
MOENV_STATIONS = [s.strip() for s in os.environ.get("MOENV_STATIONS", "內湖,松山,中山,士林").split(",") if s.strip()]

# 離線 STT / TTS 路由模式 (auto | offline | google/edge)
STT_ENGINE = os.environ.get("STT_ENGINE", "auto").strip().lower()
WHISPER_MODEL_NAME = os.environ.get("WHISPER_MODEL", "tiny").strip()
TTS_ENGINE = os.environ.get("TTS_ENGINE", "auto").strip().lower()
EDGE_TTS_VOICE = os.environ.get("EDGE_TTS_VOICE", "zh-TW-HsiaoChenNeural").strip()
EDGE_TTS_RATE = os.environ.get("EDGE_TTS_RATE", "+8%").strip()
PIPER_MODEL_PATH = os.environ.get(
    "PIPER_MODEL_PATH",
    os.path.join(BASE_DIR, "models", "piper", "zh_CN-huayan-medium.onnx")
).strip()

WHISPER_INITIAL_PROMPT = (
    "繁體中文語音指令：老法師, Hey AI, Hey 賈維斯, 空氣品質, 系統狀態, "
    "台積電股價, 大盤, 財經新聞, 科技新聞, 國際新聞, 上網搜尋, "
    "播放音樂, 停止播放, 停止音樂, 音量加, 音量減, 上一首, 下一首, 加入最愛, "
    "停止音訊, 現場畫面, 拍照, 螢幕喚醒, 關閉螢幕, 計時五分鐘, 查看計時, 取消計時, "
    "早上七點半鬧鐘, 查看鬧鐘, 取消鬧鐘, 助理狀態, 中止任務, 清除記憶。"
)

SCREEN_OFF_TIMEOUT = 480.0
AWAY_TIMEOUT = 900.0
SPIDER_IDLE_TIMEOUT = 15.0
CONFIRM_PRESENCE_SEC = 0.25
POMODORO_REMIND = 3600.0
VOICE_AUTH_GRACE_SEC = 3.0

# 統一喚醒詞（已將「小愛」更換為「老法師」）
WAKE_WORDS = [
    "hey賈維斯", "hey,賈維斯", "hey, 賈維斯", "hey 賈維斯",
    "嘿賈維斯", "嘿,賈維斯", "嘿 賈維斯", "黑賈維斯", "hey jarvis",
    "假維斯", "賈維斯",
    "heyai", "hey ai", "hey, ai", "嘿 ai", "嘿ai", "黑ai", "黑愛", "嘿愛",
    "老法師", "hey老法師", "hey 老法師", "嘿老法師", "嘿 老法師"
]

YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = "face_recognition_sface_2021dec.onnx"

# Antigravity CLI 安全橋接設定 (Telegram /agy 保留)
AGY_ENABLED = os.environ.get("AGY_ENABLED", "true").lower() in ("1", "true", "yes", "on")
AGY_BIN = os.environ.get("AGY_BIN", "agy").strip() or "agy"
AGY_HEADLESS_ARGS = os.environ.get("AGY_HEADLESS_ARGS", "").strip()
AGY_WORKDIR = os.environ.get("AGY_WORKDIR", "").strip() or BASE_DIR
try:
    AGY_TIMEOUT_SEC = max(15, int(os.environ.get("AGY_TIMEOUT_SEC", "120")))
except ValueError:
    AGY_TIMEOUT_SEC = 120

PRECOMP_HANNING_2048 = np.hanning(2048).astype(np.float32)
PRECOMP_HANNING_1024 = np.hanning(1024).astype(np.float32)

# 預計算雷達 64 條射線的 cos/sin 與 RGB 顏色（避免每幀重複做三角函數計算）
RADAR_LUT = [
    (
        math.cos(math.radians(i * (360.0 / 64.0) - 90.0)),
        math.sin(math.radians(i * (360.0 / 64.0) - 90.0)),
        (int(255 * (1 - i / 64.0)), int(120 * math.sin(math.pi * i / 64.0)), int(255 * i / 64.0)),
    )
    for i in range(64)
]

# ================= 硬體初始化 =================
SPI_BAUDRATE = 24000000
CS_PIN, DC_PIN, RST_PIN = board.D17, board.D24, board.D22


class _FallbackDigitalPin:
    def __init__(self, initial=False):
        self.direction = None
        self.value = initial


class _FallbackPWMOut:
    def __init__(self, frequency=880, duty_cycle=0):
        self.frequency = frequency
        self.duty_cycle = duty_cycle


def _init_digital_out(pin, initial=False):
    try:
        p = digitalio.DigitalInOut(pin)
        p.direction = digitalio.Direction.OUTPUT
        p.value = initial
        return p
    except Exception as e:
        Log.warn(f"GPIO {pin} 忙碌或不可用，改用虛擬腳位 ({e})")
        return _FallbackDigitalPin(initial=initial)


def _init_pwm_out(pin, frequency=880, duty_cycle=0):
    try:
        return pwmio.PWMOut(pin, frequency=frequency, duty_cycle=duty_cycle)
    except Exception as e:
        Log.warn(f"PWM {pin} 忙碌或不可用，改用虛擬蜂鳴器 ({e})")
        return _FallbackPWMOut(frequency=frequency, duty_cycle=duty_cycle)


backlight = _init_digital_out(board.D12, initial=True)
status_led_red = _init_digital_out(board.D26)
status_led_blue = _init_digital_out(board.D27)
status_led_green = _init_digital_out(board.D6)
buzzer = _init_pwm_out(board.D13, frequency=880, duty_cycle=0)
_buzzer_lock = threading.Lock()
disp = None
NEIHU_LAT, NEIHU_LON = 25.0830, 121.5868

# ================= 全域狀態字典 =================
station_state = {
    "running": True, "screen_on": True, "mode": "DASHBOARD", "presence": "AWAY",
    "face_locked": False, "last_auth_face_ts": 0.0, "auth_user": "劉老師",
    "raw_candidate": "無目標", "face_score": 0.0, "face_pct": 0.0, "last_best_box": None,
    "sim_threshold": 0.42,
    "vote_window": deque(maxlen=4),
    "last_seen_ts": time.time(),
    "continuous_seen_start": 0.0, "work_session_start": time.time(), "reminded_pomodoro": False,
    "volume": 3.0, "speaking": False, "temp": "--.-", "hum": "--", "pop": "--",
    "aqi": "--", "pm25": "--", "aqi_status": "未知", "aqi_station": "內湖", "aqi_updated_at": "--:--",
    "weather_desc": "更新中", "env_updated_at": "--:--", "ping_ms": "--", "net_ok": True,

    # 地端 Ollama 狀態
    "ollama_ok": False, "ollama_last_tps": 0.0, "ai_busy": False,
    "waiting_command": False, "command_ts": 0.0,
    "last_user_question": "", "last_morning_brief_date": "",
    "card_title": "", "card_text": "", "card_theme": "AI",
    "card_hold_until": 0.0, "card_hold_total": 4.0,
    "emotion": None, "emotion_start_ts": 0.0, "emotion_until": 0.0,
    "image_frame": None, "image_until": 0.0, "image_caption": "",

    "alarms": [], "timers": [], "ringing_type": None,

    "cpu_temp": 0.0, "cpu_load": 0.0, "mem_used_gb": 0.0, "mem_total_gb": 0.0, "mem_pct": 0.0,
    "disk_used_gb": 0.0, "disk_total_gb": 0.0, "disk_pct": 0.0, "uptime_str": "--", "ip_addr": "--",
    "indoor_temp": None, "indoor_hum": None, "mic_level": 0.0, "mic_bars": np.zeros(16, dtype=np.float32), "mic_status": "需解鎖",
    "last_heard": "等待解鎖...", "last_heard_time": "--:--", "mic_trigger_thresh": 14.0,
    "fft": np.zeros(64, dtype=np.float32), "max_fft_profile": np.full(64, 1e-5, dtype=np.float32),
    "voice_cmd_chunks": [], "voice_pre_roll": deque(maxlen=VOICE_PRE_ROLL_FRAMES),
    "voice_active_frames": 0, "voice_silence_frames": 0,
    "recognizing_wake": False, "force_record_frames": 0,

    "latest_frame_rgb": None,
    "latest_frame_ts": 0.0,
    "pending_delete_music_path": "",
    "pending_delete_music_until": 0.0,
}

music_delete_lock = threading.Lock()
music_state = {
    "thread": None, "stop_event": threading.Event(), "skip_event": threading.Event(),
    "playlist": [], "idx": 0, "proc": None, "current_song": None,
    "pending_delete_song": None,
}

agy_lock = threading.Lock()
agy_state = {
    "running": False, "aborted": False, "proc": None, "start_ts": 0.0, "last_cmd": "",
}

ollama_history_lock = threading.Lock()
ollama_history = deque(maxlen=OLLAMA_HISTORY_TURNS * 2)

_whisper_lock = threading.Lock()
_whisper_model = None

smart_cache_lock = threading.Lock()
smart_answer_cache = OrderedDict()
SMART_CACHE_MAX = 60


def _normalize_cache_key(text: str) -> str:
    return re.sub(
        r"(請問|幫我|請|上網|搜尋|搜索|查一下|查查看|查詢|一下|嗎|呢|啊|的|[？?。，,!！\s])",
        "",
        (text or "").strip().lower(),
    )


def _get_query_ttl(text: str):
    t = (text or "").lower()
    if RE_LOCAL_HOST_QUERY.search(t) or any(k in t for k in ("幾點", "現在時間", "系統狀態", "ping", "計時", "鬧鐘", "音量", "音樂", "拍照")):
        return 0, "即時狀態"
    if any(k in t for k in ("股價", "股票", "大盤", "指數", "匯率", "報價", "行情", "比特幣")):
        return 120, "財經行情"
    if any(k in t for k in ("交通", "路況", "國道", "高速公路", "塞車", "車流")):
        return 300, "即時路況"
    if any(k in t for k in ("新聞", "最新", "頭條", "快訊")):
        return 900, "即時新聞"
    if any(k in t for k in ("天氣", "氣溫", "下雨", "降雨", "空品", "aqi", "pm2.5")):
        return 3600, "氣象空品"
    return 86400, "一般知識"


def _smart_cache_get(user_text: str):
    key = _normalize_cache_key(user_text)
    if not key:
        return None
    now = time.time()
    with smart_cache_lock:
        item = smart_answer_cache.get(key)
        if not item:
            return None
        reply, expire_at, category = item
        if now >= expire_at:
            smart_answer_cache.pop(key, None)
            return None
        smart_answer_cache.move_to_end(key)
        Log.ok(f"⚡ [智慧記憶命中] 類別={category} | 剩餘效期={int(expire_at - now)}s")
        return reply


def _smart_cache_put(user_text: str, reply: str):
    ttl, category = _get_query_ttl(user_text)
    key = _normalize_cache_key(user_text)
    if ttl <= 0 or not key or not reply or reply.startswith("抱歉劉老師"):
        return
    with smart_cache_lock:
        while len(smart_answer_cache) >= SMART_CACHE_MAX:
            smart_answer_cache.popitem(last=False)
        smart_answer_cache[key] = (reply, time.time() + ttl, category)


tts_cache_lock = threading.Lock()
tts_audio_cache = OrderedDict()
TTS_CACHE_MAX = 40
precomputed_briefings = {}


# ================= WebRTC VAD 人聲活動偵測 =================
def _is_webrtc_speech(mono_48k: np.ndarray) -> bool:
    """檢查 48kHz 音訊幀是否含人聲特徵（對 INMP441 自動做峰值正規化）"""
    if not (_webrtc_vad is not None and USE_WEBRTC_VAD):
        return True
    try:
        n = len(mono_48k)
        if n < 960:
            return True
        peak = float(np.max(np.abs(mono_48k)))
        if peak < 1e-6:
            return False
        gain = min(50.0, 0.5 / peak)
        pcm16 = np.clip(mono_48k * gain * 32767.0, -32768, 32767).astype(np.int16)
        if _webrtc_vad.is_speech(pcm16[:960].tobytes(), 48000):
            return True
        if n >= 1920 and _webrtc_vad.is_speech(pcm16[960:1920].tobytes(), 48000):
            return True
        return False
    except Exception:
        return True


# ================= MOENV 環境部即時空品 + Open-Meteo 自動備援 =================
def _fetch_open_meteo_aqi():
    """免金鑰備援：以內湖座標取得即時 US AQI 與 PM2.5"""
    url = (
        f"https://air-quality-api.open-meteo.com/v1/air-quality"
        f"?latitude={NEIHU_LAT}&longitude={NEIHU_LON}&current=us_aqi,pm2_5&timezone=Asia%2FTaipei"
    )
    try:
        curr = requests.get(url, timeout=8).json().get("current", {})
        if "us_aqi" in curr and curr["us_aqi"] is not None:
            aqi_val = int(round(float(curr["us_aqi"])))
            pm25_val = f"{float(curr.get('pm2_5', 0.0)):.1f}"
            status = (
                "良好" if aqi_val <= 50 else
                "普通" if aqi_val <= 100 else
                "對敏感族群不健康" if aqi_val <= 150 else
                "不健康"
            )
            station_state["aqi"] = str(aqi_val)
            station_state["pm25"] = pm25_val
            station_state["aqi_status"] = status
            station_state["aqi_station"] = "內湖備援"
            station_state["aqi_updated_at"] = datetime.now().strftime("%H:%M")
            Log.sys(f"🍃 Open-Meteo 內湖空品更新: AQI={aqi_val} ({status}) PM2.5={pm25_val}")
            return True
    except Exception as e:
        Log.warn(f"Open-Meteo 空品備援失敗: {e}", throttle_key="om_aqi_err", min_interval=300.0)
    return False


def fetch_moenv_aqi():
    if MOENV_API_KEY:
        url = (
            f"https://data.moenv.gov.tw/api/v2/aqx_p_432"
            f"?api_key={MOENV_API_KEY}&limit=200&format=JSON"
        )
        try:
            resp = requests.get(url, timeout=12)
            if resp.ok:
                data = resp.json()
                if isinstance(data, list):
                    records = data
                elif isinstance(data, dict):
                    records = data.get("records") or []
                else:
                    records = []

                by_site = {
                    str(r.get("sitename", r.get("SiteName", ""))).strip(): r
                    for r in records
                    if isinstance(r, dict)
                }
                for site in MOENV_STATIONS:
                    rec = by_site.get(site)
                    if not rec:
                        continue
                    aqi_raw = str(rec.get("aqi", rec.get("AQI", ""))).strip()
                    if aqi_raw and aqi_raw != "-":
                        station_state["aqi"] = aqi_raw
                        station_state["pm25"] = str(rec.get("pm2.5", rec.get("PM2.5", "--"))).strip()
                        station_state["aqi_status"] = str(rec.get("status", rec.get("Status", "未知"))).strip()
                        station_state["aqi_station"] = site
                        station_state["aqi_updated_at"] = datetime.now().strftime("%H:%M")
                        Log.sys(
                            f"🍃 MOENV 空品更新 ({site}): AQI={station_state['aqi']} "
                            f"({station_state['aqi_status']}) PM2.5={station_state['pm25']}"
                        )
                        return True
                Log.warn(
                    f"MOENV 回傳 {len(records)} 筆但未匹配測站 {MOENV_STATIONS}，改用備援。",
                    throttle_key="moenv_nomatch", min_interval=300.0
                )
            else:
                Log.warn(
                    f"MOENV API HTTP {resp.status_code}，改用備援。",
                    throttle_key="moenv_http", min_interval=300.0
                )
        except Exception as e:
            Log.warn(
                f"MOENV 空品連線失敗 ({e})，改用備援。",
                throttle_key="moenv_err", min_interval=300.0
            )
    else:
        Log.warn(
            "未設定 MOENV_API_KEY，自動改用 Open-Meteo 內湖空品。",
            throttle_key="moenv_nokey", min_interval=1800.0
        )

    return _fetch_open_meteo_aqi()


# ================= 共用核心功能（語音與 Telegram 同步呼叫） =================
def _fmt_vol(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def adjust_volume_cmd(delta: float = None, target: float = None) -> str:
    if target is not None:
        new_vol = max(0.25, min(10.0, round(float(target) * 4) / 4.0))
        station_state["volume"] = new_vol
        play_tone(1600, 0.05)
        return f"音量已設定為 {_fmt_vol(new_vol)}。"
    if delta is not None:
        old_vol = station_state["volume"]
        new_vol = max(0.25, min(10.0, round((old_vol + delta) * 4) / 4.0))
        station_state["volume"] = new_vol
        play_tone(1800 if delta > 0 else 1200, 0.05)
        if delta > 0:
            return f"音量調高至 {_fmt_vol(new_vol)}。" if new_vol > old_vol else "音量已達最大值 10。"
        return f"音量調低至 {_fmt_vol(new_vol)}。" if new_vol < old_vol else "音量已達最小值 0.25。"
    return f"目前音量為 {_fmt_vol(station_state['volume'])}。"


def capture_and_push_snapshot(chat_id=None):
    """擷取現場畫面：存檔至 snapshots/，若有設定 Telegram 則同步推播"""
    frame_rgb = station_state.get("latest_frame_rgb")
    if frame_rgb is None or (time.time() - station_state["latest_frame_ts"] >= 3.0):
        return False, "攝影機正處於休眠或未就緒，請稍後再試。"

    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    if station_state.get("last_best_box") is not None and station_state["mode"] == "DASHBOARD":
        bx, by, bw, bh = station_state["last_best_box"]
        cv2.rectangle(
            frame_bgr, (bx, by), (bx + bw, by + bh),
            (0, 255, 0) if station_state["face_locked"] else (0, 0, 255), 3
        )

    os.makedirs(SNAPSHOT_DIR, exist_ok=True)
    ts_name = datetime.now().strftime("snap_%Y%m%d_%H%M%S.jpg")
    save_path = os.path.join(SNAPSHOT_DIR, ts_name)
    ok_enc, buffer = cv2.imencode('.jpg', frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok_enc:
        Log.error("現場畫面 JPEG 編碼失敗")
        return False, "畫面編碼失敗，請稍後再試。"

    try:
        with open(save_path, "wb") as f:
            f.write(buffer.tobytes())
    except Exception as e:
        Log.exc(f"現場畫面存檔失敗: {e}")

    target_chat = chat_id or TG_ALLOWED_CHAT_ID
    if TG_TOKEN and target_chat:
        url_photo = f"https://api.telegram.org/bot{TG_TOKEN}/sendPhoto"
        try:
            requests.post(
                url_photo,
                data={"chat_id": target_chat, "caption": f"📸 現場畫面 ({datetime.now().strftime('%H:%M:%S')})"},
                files={"photo": (ts_name, buffer.tobytes(), "image/jpeg")},
                timeout=8
            )
            Log.ok(f"📸 已擷取現場畫面並傳送至 Telegram ({ts_name})")
            return True, "已拍下現場畫面並傳送到您的 Telegram。"
        except Exception as e:
            Log.exc(f"TG 發送照片失敗: {e}")
            return True, "已拍下現場畫面並儲存在本機，但傳送 Telegram 失敗。"

    Log.ok(f"📸 已擷取現場畫面存檔於本機 ({save_path})")
    return True, "已拍下現場畫面並儲存在本機。"


def build_system_status_report(for_voice: bool = False) -> str:
    now_t = time.time()
    active_timers = [max(0, int(t["end_time"] - now_t)) for t in station_state["timers"] if t["active"]]
    active_alarms = [a["time"] for a in station_state["alarms"] if a["active"]]
    llm_state = "連線正常" if station_state["ollama_ok"] else "離線"
    has_aqi = station_state["aqi"] != "--"

    if for_voice:
        parts = [
            f"報告劉老師，內湖目前{station_state['weather_desc']}，氣溫 {station_state['temp']} 度，濕度 {station_state['hum']}%。"
        ]
        if has_aqi:
            parts.append(
                f"{station_state['aqi_station']}測站空氣品質 AQI {station_state['aqi']}，狀態{station_state['aqi_status']}，PM2.5 為 {station_state['pm25']}。"
            )
        parts.append(
            f"主機溫度 {station_state['cpu_temp']:.1f} 度，網路 Ping {station_state['ping_ms']} 毫秒，音量 {_fmt_vol(station_state['volume'])}，地端模型{llm_state}。"
        )
        if active_timers:
            parts.append(f"目前有 {len(active_timers)} 個計時器運作中，最近一個剩餘 {min(active_timers)} 秒。")
        if active_alarms:
            parts.append(f"已設定鬧鐘：{'、'.join(active_alarms)}。")
        return "".join(parts)

    t_msg = [f"⏱ 計時器 {i+1}: 剩餘 {sec} 秒" for i, sec in enumerate(active_timers)]
    a_msg = [f"🔔 鬧鐘 {i+1}: {tm}" for i, tm in enumerate(active_alarms)]
    with ollama_history_lock:
        hist_turns = len(ollama_history) // 2

    aqi_line = (
        f"🍃 空品({station_state['aqi_station']}): AQI {station_state['aqi']} ({station_state['aqi_status']}) | PM2.5: {station_state['pm25']}\n"
        if has_aqi else "🍃 空品: 更新中或未取得資料\n"
    )
    web_status = "已啟用" if (HAS_WEB_TOOLS and OLLAMA_ENABLE_WEB_TOOLS) else "未啟用"
    vad_status = f"開(模式{WEBRTC_VAD_MODE})" if (HAS_WEBRTC_VAD and USE_WEBRTC_VAD) else "關"
    status_msg = (
        f"📍 台北內湖 ({station_state['weather_desc']})\n"
        f"🌡️ 氣溫: {station_state['temp']}°C | 💧 濕度: {station_state['hum']}%\n"
        f"{aqi_line}"
        f"🖥️ CPU: {station_state['cpu_temp']:.1f}°C | 🌐 Ping: {station_state['ping_ms']}ms\n"
        f"🤖 地端 AI: {OLLAMA_MODEL} ({llm_state} | threads={OLLAMA_NUM_THREADS} | keep_alive={OLLAMA_KEEP_ALIVE} | 記憶 {hist_turns}/{OLLAMA_HISTORY_TURNS} 輪)\n"
        f"🌍 網路工具: {web_status} (FastSearch:{'開' if OLLAMA_FAST_SEARCH else '關'})\n"
        f"🎙️ 語音引擎: STT={STT_ENGINE} / TTS={TTS_ENGINE}({EDGE_TTS_VOICE}) | VAD={vad_status}\n"
        f"🔊 主音量: {_fmt_vol(station_state['volume'])} | 🔔 UI提示音: {'開' if BUZZER_UI_BEEP else '靜音'}\n"
        f"🛠️ AGY: {'執行中' if agy_state['running'] else ('待命' if AGY_ENABLED else '停用')}\n\n"
    )
    status_msg += "\n".join(t_msg) + "\n" if t_msg else ""
    status_msg += "\n".join(a_msg) + "\n" if a_msg else ""
    if not t_msg and not a_msg:
        status_msg += "目前無設定鬧鐘或計時器。"
    return status_msg.strip()


def stop_all_audio_cmd():
    if station_state.get("ringing_type"):
        station_state["ringing_type"] = None
    stop_music_cmd()


# ================= Telegram 動態面板與文字工具 =================
def build_music_inline_keyboard():
    return {
        "inline_keyboard": [
            [
                {"text": "⏮ 上一首", "callback_data": "music_prev"},
                {"text": "⏹ 停止音樂", "callback_data": "music_stop"},
                {"text": "⏭ 下一首", "callback_data": "music_next"},
            ],
            [
                {"text": "🔉 音量減", "callback_data": "music_vol_down"},
                {"text": "❤️ 加入最愛", "callback_data": "music_fav"},
                {"text": "🔊 音量加", "callback_data": "music_vol_up"},
            ],
            [
                {"text": "🗑️ 刪除目前歌曲", "callback_data": "music_del_ask"},
            ],
            [
                {"text": "🛑 停止音訊", "callback_data": "music_stop_all"},
                {"text": "🔙 返回主選單", "callback_data": "music_main"},
            ],
        ]
    }


_tg_image_cb_cache = {}


def _make_tg_image_callback_data(path_obj) -> str:
    """為本地圖片按鈕產生符合 Telegram 64 bytes 上限的 callback_data。"""
    p_str = str(path_obj)
    fname = os.path.basename(p_str)
    direct = f"img_show:{fname}"
    if len(direct.encode("utf-8")) <= 64:
        _tg_image_cb_cache[direct] = p_str
        return direct
    digest = hashlib.sha1(p_str.encode("utf-8")).hexdigest()[:12]
    token = f"img_h:{digest}"
    _tg_image_cb_cache[token] = p_str
    return token


def _resolve_tg_image_callback_path(data: str):
    """安全解析圖片按鈕 callback_data，僅允許回傳 LOCAL_IMAGES_DIR 內的實體圖檔。"""
    if not (HAS_IMAGE_VIEWER and image_viewer is not None):
        return None
    base_dir = Path(image_viewer.LOCAL_IMAGES_DIR).resolve()

    def _is_valid_local_file(p: Path) -> bool:
        try:
            rp = p.resolve()
            if os.path.commonpath([str(base_dir), str(rp)]) != str(base_dir):
                return False
            return rp.is_file() and rp.suffix.lower() in image_viewer.IMAGE_EXTS
        except Exception:
            return False

    cached = _tg_image_cb_cache.get(data)
    if cached:
        p = Path(cached)
        if _is_valid_local_file(p):
            return p

    try:
        candidates = image_viewer.list_local_images(limit=100)
    except Exception:
        candidates = []

    if data.startswith("img_show:"):
        target_name = data[len("img_show:"):]
        if not target_name or "/" in target_name or "\\" in target_name or ".." in target_name:
            return None
        for p in candidates:
            if p.name == target_name and _is_valid_local_file(p):
                return p
        direct_p = base_dir / target_name
        if _is_valid_local_file(direct_p):
            return direct_p
    elif data.startswith("img_h:"):
        target_hash = data[len("img_h:"):]
        for p in candidates:
            if hashlib.sha1(str(p).encode("utf-8")).hexdigest()[:12] == target_hash and _is_valid_local_file(p):
                return p
    return None


def build_images_inline_keyboard(limit: int = 6):
    """建立 Telegram 圖片相簿控制面板 InlineKeyboard。"""
    rows = [
        [{"text": "🖼️ 顯示最新本地照片", "callback_data": "img_latest"}],
    ]
    if HAS_IMAGE_VIEWER and image_viewer is not None:
        try:
            local_imgs = image_viewer.list_local_images(limit=limit)
        except Exception as e:
            Log.file_warn(f"列出本地圖片失敗: {e}")
            local_imgs = []
        for p in local_imgs:
            fname = p.name
            label = (fname[:28] + "…") if len(fname) > 29 else fname
            cb_data = _make_tg_image_callback_data(p)
            rows.append([{"text": f"📷 {label}", "callback_data": cb_data}])
    rows.append([
        {"text": "✖️ 關閉螢幕圖片", "callback_data": "img_close"},
        {"text": "🔙 返回主選單", "callback_data": "music_main"},
    ])
    return {"inline_keyboard": rows}


def build_images_panel_text(limit: int = 6) -> str:
    """組合圖片相簿面板說明文字。"""
    cnt = 0
    if HAS_IMAGE_VIEWER and image_viewer is not None:
        try:
            cnt = len(image_viewer.list_local_images(limit=limit))
        except Exception:
            cnt = 0
    status_line = (
        f"📂 目前列出最新 {cnt} 張本地照片（點擊按鈕即可投影至螢幕）。"
        if cnt > 0
        else "📂 目前本地 images/ 目錄尚無照片。"
    )
    return (
        "🖼️ 圖片相簿控制面板\n"
        f"{status_line}\n\n"
        "💡 直接傳送照片給機器人，會自動投影至 TFT-LCD 並存入本地 images/ 目錄。"
    )


def _project_image_to_tft(pil_img, caption: str, duration: float = 30.0):
    """喚醒背光並將已渲染好的 PIL 圖片投影至 ST7789（切換為 IMAGE_VIEW）。"""
    now_ts = time.time()
    station_state["last_seen_ts"] = now_ts
    if not station_state.get("screen_on", False) or not getattr(backlight, "value", True):
        set_screen_power(True)
        backlight.value = True
    station_state["image_frame"] = pil_img
    station_state["image_caption"] = caption
    station_state["image_until"] = now_ts + duration
    station_state["emotion"] = None
    station_state["emotion_start_ts"] = 0.0
    station_state["emotion_until"] = 0.0
    station_state["card_hold_until"] = 0.0
    station_state["mode"] = "IMAGE_VIEW"


def _project_local_image_path_to_tft(img_path, duration: float = 30.0) -> tuple[bool, str]:
    """讀取本地圖片檔案、等比例渲染並投影至 ST7789。"""
    if not (HAS_IMAGE_VIEWER and image_viewer is not None):
        return False, "⚠️ 圖片顯示模組尚未就緒，無法投影照片。"
    try:
        p = Path(img_path)
        raw_bytes = p.read_bytes()
        width = disp.width if isinstance(getattr(disp, "width", None), int) else 240
        height = disp.height if isinstance(getattr(disp, "height", None), int) else 320
        img = image_viewer.render_image_bytes(raw_bytes, width, height)
        if img is None:
            return False, f"⚠️ 圖片解碼失敗：{p.name}"
        _project_image_to_tft(img, p.name, duration=duration)
        Log.ok(f"🖼️ [TG 相簿投影] 檔案={p.name} | 尺寸={width}x{height} | 顯示 {duration:.1f}s")
        return True, f"🖼️ 已將本地照片「{p.name}」投影至 TFT-LCD（顯示 {int(duration)} 秒）！"
    except Exception as e:
        Log.exc(f"🖼️ 讀取或投影本地照片失敗 ({img_path}): {e}")
        return False, f"⚠️ 投影本地照片失敗：{e}"


def send_tg_message(chat_id, text, menu="main", reply_markup=None):
    if not TG_TOKEN or not chat_id:
        return
    url = f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage"
    payload = {"chat_id": chat_id, "text": text}

    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    elif menu == "music":
        payload["reply_markup"] = build_music_inline_keyboard()
    elif menu == "images":
        payload["reply_markup"] = build_images_inline_keyboard(limit=6)
    elif menu is not None:
        if menu == "timer":
            kb = [
                [{"text": "⏱ +1 分鐘"}, {"text": "⏱ +5 分鐘"}, {"text": "⏱ +10 分鐘"}],
                [{"text": "🛑 取消計時"}, {"text": "👀 查看狀態"}],
                [{"text": "🔙 返回主選單"}]
            ]
        elif menu == "alarm":
            kb = [
                [{"text": "🌅 設 07:00"}, {"text": "🌅 設 07:30"}, {"text": "🌅 設 08:00"}],
                [{"text": "🛑 取消鬧鐘"}, {"text": "👀 查看狀態"}],
                [{"text": "🔙 返回主選單"}]
            ]
        else:
            kb = [
                [{"text": "📊 系統狀態"}, {"text": "📸 現場畫面"}],
                [{"text": "🎵 音樂面板"}, {"text": "🖼️ 圖片相簿"}],
                [{"text": "⏱ 計時面板"}, {"text": "🔔 鬧鐘面板"}],
                [{"text": "💡 螢幕喚醒"}, {"text": "🛑 停止音訊"}],
                [{"text": "🛠️ AGY 助理"}, {"text": "📚 知識庫指引"}, {"text": "🤖 AGY指引"}]
            ]
        payload["reply_markup"] = {"keyboard": kb, "resize_keyboard": True}

    try:
        resp = _tg_session.post(url, json=payload, timeout=8)
        if not resp.ok:
            Log.file_warn(f"TG sendMessage HTTP {resp.status_code}: {resp.text[:200]}", throttle_key="tg_send_http", min_interval=5.0)
    except Exception as e:
        Log.file_warn(f"TG sendMessage 失敗: {e}", throttle_key="tg_send_err", min_interval=5.0)


def answer_tg_callback_query(callback_query_id, text=None, show_alert=False):
    if not TG_TOKEN or not callback_query_id:
        return
    url = f"https://api.telegram.org/bot{TG_TOKEN}/answerCallbackQuery"
    payload = {"callback_query_id": callback_query_id}
    if text:
        payload["text"] = text
    if show_alert:
        payload["show_alert"] = True
    try:
        resp = _tg_session.post(url, json=payload, timeout=8)
        if not resp.ok:
            Log.file_warn(
                f"TG answerCallbackQuery HTTP {resp.status_code}: {resp.text[:200]}",
                throttle_key="tg_cb_http",
                min_interval=5.0,
            )
    except Exception as e:
        Log.file_warn(f"TG answerCallbackQuery 失敗: {e}", throttle_key="tg_cb_err", min_interval=5.0)


def edit_tg_message(chat_id, message_id, text, reply_markup=None):
    if not TG_TOKEN or not chat_id or message_id is None:
        return
    url = f"https://api.telegram.org/bot{TG_TOKEN}/editMessageText"
    payload = {"chat_id": chat_id, "message_id": message_id, "text": text}
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    try:
        resp = _tg_session.post(url, json=payload, timeout=8)
        if not resp.ok:
            Log.file_warn(
                f"TG editMessageText HTTP {resp.status_code}: {resp.text[:200]}",
                throttle_key="tg_edit_http",
                min_interval=5.0,
            )
    except Exception as e:
        Log.file_warn(f"TG editMessageText 失敗: {e}", throttle_key="tg_edit_err", min_interval=5.0)


def send_tg_long_message(chat_id, text, menu=None, chunk_size=3800):
    clean = strip_ansi(text).strip() or "(無輸出內容)"
    chunks = []
    while len(clean) > chunk_size:
        split_at = clean.rfind("\n", 0, chunk_size)
        if split_at <= 0:
            split_at = chunk_size
        chunks.append(clean[:split_at])
        clean = clean[split_at:].lstrip("\n")
    chunks.append(clean)
    for i, part in enumerate(chunks):
        prefix = f"[{i+1}/{len(chunks)}]\n" if len(chunks) > 1 else ""
        send_tg_message(chat_id, prefix + part, menu if i == len(chunks) - 1 else None)


# ================= Antigravity CLI 安全橋接引擎 =================
def _is_agy_prompt_blocked(prompt_text: str):
    for regex in AGY_BLOCKED_REGEXES:
        if regex.search(prompt_text):
            return regex.pattern
    return None


def _kill_process_group(proc):
    if proc is None:
        return
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
        for _ in range(5):
            if proc.poll() is not None:
                return
            time.sleep(0.1)
        if proc.poll() is None:
            os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception as e:
        Log.file_warn(f"終止子程序群組失敗: {e}")
        try:
            proc.kill()
        except Exception:
            pass


def stop_agy_task(chat_id=None):
    with agy_lock:
        if not agy_state["running"]:
            if chat_id:
                send_tg_message(chat_id, "ℹ️ 目前沒有執行中的 AGY 任務。", None)
            return False
        agy_state["aborted"] = True
        proc = agy_state["proc"]
    _kill_process_group(proc)
    Log.warn("🛠️ 已中止執行中的 AGY 任務")
    if chat_id:
        send_tg_message(chat_id, "🛑 已發送中止訊號給執行中的 AGY 任務。", None)
    return True


def get_agy_status_text():
    agy_path = shutil.which(AGY_BIN)
    with agy_lock:
        running = agy_state["running"]
        elapsed = int(time.time() - agy_state["start_ts"]) if running else 0
        last_cmd = agy_state["last_cmd"]
    lines = [
        "🛠️ Antigravity CLI (agy) 橋接狀態",
        f"啟用狀態: {'已啟用' if AGY_ENABLED else '已停用'}",
        f"執行檔: {agy_path if agy_path else f'找不到 ({AGY_BIN})'}",
        f"工作目錄: {AGY_WORKDIR}",
        f"附加參數: {AGY_HEADLESS_ARGS if AGY_HEADLESS_ARGS else '(無)'}",
        f"逾時限制: {AGY_TIMEOUT_SEC} 秒",
        f"錯誤日誌: {LOG_FILE}",
        f"目前任務: {'執行中 (' + str(elapsed) + 's)' if running else '閒置'}",
    ]
    if last_cmd:
        lines.append(f"最近指令: {last_cmd}")
    return "\n".join(lines)


def run_agy_task_async(chat_id, prompt_text):
    if not TG_ALLOWED_CHAT_ID or chat_id != TG_ALLOWED_CHAT_ID:
        return
    if not AGY_ENABLED:
        send_tg_message(chat_id, "⚠️ AGY 橋接已在 .env 中停用。", None)
        return
    prompt_text = (prompt_text or "").strip()
    if not prompt_text:
        send_tg_message(chat_id, "請在 /agy 後方輸入指令，例如：\n/agy 檢查 logs/ollama_ai.log 最近的 ERROR", None)
        return

    blocked = _is_agy_prompt_blocked(prompt_text)
    if blocked:
        Log.warn(f"🛠️ AGY 攔截高風險指令關鍵字: {blocked}")
        send_tg_message(chat_id, "⛔ 偵測到高風險指令字樣，已基於安全原則攔截。", None)
        return

    agy_path = shutil.which(AGY_BIN)
    if not agy_path:
        send_tg_message(chat_id, f"⚠️ 找不到指令 `{AGY_BIN}`。", None)
        return
    if not os.path.isdir(AGY_WORKDIR):
        send_tg_message(chat_id, f"⚠️ AGY 工作目錄不存在：{AGY_WORKDIR}", None)
        return

    with agy_lock:
        if agy_state["running"]:
            elapsed = int(time.time() - agy_state["start_ts"])
            send_tg_message(chat_id, f"⏳ 已有任務執行中（{elapsed} 秒），可輸入 /agy_stop 中止。", None)
            return
        agy_state["running"] = True
        agy_state["aborted"] = False
        agy_state["proc"] = None
        agy_state["start_ts"] = time.time()
        agy_state["last_cmd"] = prompt_text[:80]

    def _worker():
        start_t = time.time()
        proc = None
        try:
            extra_args = shlex.split(AGY_HEADLESS_ARGS) if AGY_HEADLESS_ARGS else []
            cmd_list = [agy_path] + extra_args + [prompt_text]
            child_env = os.environ.copy()
            child_env.pop("TELEGRAM_BOT_TOKEN", None)
            child_env.pop("TELEGRAM_ALLOWED_CHAT_ID", None)

            Log.ai(f"🛠️ 啟動 AGY 任務: {prompt_text[:60]}")
            send_tg_message(chat_id, f"🛠️ 已派送 AGY 任務（逾時 {AGY_TIMEOUT_SEC}s）：\n{prompt_text[:200]}", None)

            proc = subprocess.Popen(
                cmd_list, cwd=AGY_WORKDIR, env=child_env,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, errors="replace", start_new_session=True, shell=False
            )
            with agy_lock:
                agy_state["proc"] = proc

            try:
                stdout, stderr = proc.communicate(timeout=AGY_TIMEOUT_SEC)
                elapsed = time.time() - start_t
                with agy_lock:
                    was_aborted = agy_state["aborted"]
                if was_aborted:
                    send_tg_message(chat_id, f"🛑 AGY 任務已中止（耗時 {elapsed:.1f}s）。", None)
                    return

                parts = [f"🛠️ AGY 執行完成 | 狀態碼: {proc.returncode} | 耗時: {elapsed:.1f}s"]
                if stdout and stdout.strip():
                    parts.append("\n[STDOUT]\n" + strip_ansi(stdout).strip())
                if stderr and stderr.strip():
                    parts.append("\n[STDERR]\n" + strip_ansi(stderr).strip())
                send_tg_long_message(chat_id, "\n".join(parts), None)
            except subprocess.TimeoutExpired:
                _kill_process_group(proc)
                Log.warn(f"🛠️ AGY 任務逾時強制終止 ({AGY_TIMEOUT_SEC}s)")
                send_tg_message(chat_id, f"⌛ AGY 任務超過 {AGY_TIMEOUT_SEC} 秒，已強制中止。", None)
        except Exception as e:
            Log.exc(f"🛠️ AGY 執行異常: {e}")
            send_tg_message(chat_id, f"❌ AGY 執行發生例外：{e}", None)
        finally:
            if proc and proc.poll() is None:
                _kill_process_group(proc)
            with agy_lock:
                agy_state["running"] = False
                agy_state["aborted"] = False
                agy_state["proc"] = None

    threading.Thread(target=_worker, name="AGYWorker", daemon=True).start()


def mark_current_song_favorite():
    current = music_state.get("current_song")
    if not current or not os.path.exists(current):
        return "NONE", None
    stem, ext = os.path.splitext(current)
    if "_FAV" in stem.upper():
        clean_title = os.path.basename(stem).replace("_FAV", "").replace("_fav", "")
        return "ALREADY", clean_title

    new_song = f"{stem}_FAV{ext}"
    try:
        os.rename(current, new_song)
        for i in range(len(music_state["playlist"])):
            if music_state["playlist"][i] == current:
                music_state["playlist"][i] = new_song
                break
        music_state["current_song"] = new_song
        clean_title = os.path.basename(stem)
        Log.ok(f"❤️ 已將歌曲加入最愛: {os.path.basename(new_song)}")
        return "OK", clean_title
    except Exception as e:
        Log.exc(f"加入最愛失敗 ({current} -> {new_song}): {e}")
        return "ERROR", str(e)


def _is_safe_mp3_path(file_path, mp3_dir=None):
    """嚴格驗證待刪除目標必須為專案 mp3 目錄內的實體 .mp3 檔案，防範路徑穿越與符號連結逃逸。"""
    if not file_path or not isinstance(file_path, str):
        return False, "無效的檔案路徑"
    if "\x00" in file_path:
        return False, "檔案路徑包含非法字元"

    base_mp3_dir = mp3_dir or os.path.join(BASE_DIR, "mp3")
    abs_mp3_dir = os.path.abspath(base_mp3_dir)
    real_mp3_dir = os.path.realpath(base_mp3_dir)
    abs_target = os.path.abspath(file_path)
    real_target = os.path.realpath(file_path)

    try:
        if os.path.commonpath([abs_mp3_dir, abs_target]) != abs_mp3_dir:
            return False, "檔案路徑超出專案 mp3 目錄範圍"
        if os.path.commonpath([real_mp3_dir, real_target]) != real_mp3_dir:
            return False, "實際檔案路徑超出專案 mp3 目錄範圍"
    except ValueError:
        return False, "檔案路徑不在允許的目錄範圍內"

    if abs_target == abs_mp3_dir or real_target == real_mp3_dir:
        return False, "不可刪除 mp3 目錄本身"
    if os.path.islink(file_path):
        return False, "基於安全原則拒絕刪除符號連結檔案"
    if os.path.splitext(real_target)[1].lower() != ".mp3":
        return False, "僅允許刪除 .mp3 音樂檔案"
    if not os.path.isfile(real_target):
        return False, "找不到指定的音樂檔案"
    return True, real_target


def delete_current_song_cmd(song_path=None):
    """先停止播放釋放檔案、嚴格驗證路徑位於專案 mp3 目錄內、刪除實體檔並更新播放清單，有剩餘歌曲則自動播下一首。"""
    with music_delete_lock:
        target = song_path if song_path is not None else (
            music_state.get("pending_delete_song") or music_state.get("current_song")
        )
        music_state["pending_delete_song"] = None
        if not target:
            return "NONE", "⚠️ 目前沒有可刪除的歌曲。"

        # 1. 先停止目前音樂播放並等待釋放檔案控制權
        stop_music_cmd()
        proc = music_state.get("proc")
        if proc:
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass
            music_state["proc"] = None
        worker_t = music_state.get("thread")
        if worker_t and worker_t is not threading.current_thread():
            try:
                if worker_t.is_alive():
                    worker_t.join(timeout=1.5)
            except Exception:
                pass

        # 2. 嚴格驗證檔案路徑位於專案 mp3 目錄內
        mp3_dir = os.path.join(BASE_DIR, "mp3")
        ok_path, path_or_err = _is_safe_mp3_path(target, mp3_dir=mp3_dir)
        if not ok_path:
            Log.warn(f"⛔ 拒絕刪除歌曲檔案 ({target}): {path_or_err}")
            return "INVALID", f"⛔ 刪除遭拒：{path_or_err}"

        real_target = path_or_err
        filename = os.path.basename(real_target)

        # 3. 刪除實體檔案
        try:
            os.remove(real_target)
        except Exception as e:
            Log.exc(f"刪除歌曲檔案失敗 ({real_target}): {e}")
            return "ERROR", f"⚠️ 刪除檔案失敗：{e}"

        # 4. 更新播放清單與目前曲目狀態
        old_playlist = list(music_state.get("playlist") or [])
        old_idx = int(music_state.get("idx") or 0)
        new_playlist = []
        removed_before_idx = 0
        for i, p in enumerate(old_playlist):
            try:
                same = (p == target) or (os.path.realpath(p) == real_target)
            except Exception:
                same = (p == target)
            if same:
                if i < old_idx:
                    removed_before_idx += 1
            else:
                new_playlist.append(p)
        music_state["playlist"] = new_playlist
        music_state["idx"] = max(0, min(old_idx - removed_before_idx, len(new_playlist)))
        if music_state.get("current_song") == target:
            music_state["current_song"] = None

        Log.ok(f"🗑️ 已永久刪除歌曲檔案: {filename}")

        # 5. 若還有其他歌曲則自動播放下一首
        remaining = glob.glob(os.path.join(mp3_dir, "*.mp3"))
        if remaining:
            played_ok, play_msg = play_music_cmd()
            if played_ok:
                return "OK", f"🗑️ 已永久刪除歌曲：{filename}\n⏭️ 尚餘 {len(remaining)} 首歌曲，已自動播放下一首。"
            return "OK", f"🗑️ 已永久刪除歌曲：{filename}\n⚠️ 自動播放下一首失敗：{play_msg}"

        music_state["playlist"] = []
        music_state["idx"] = 0
        music_state["current_song"] = None
        return "OK", f"🗑️ 已永久刪除歌曲：{filename}\nℹ️ 音樂資料夾目前已無其他歌曲。"


def _delete_current_music_file(song_path=None):
    """安全刪檔與自動切歌入口（委派至既有 delete_current_song_cmd）。"""
    return delete_current_song_cmd(song_path=song_path)


def handle_tg_callback_query(cb: dict) -> bool:
    """處理 Telegram InlineKeyboard CallbackQuery（包含音樂控制與兩段式刪歌確認）。"""
    if not isinstance(cb, dict):
        return False
    cb_id = str(cb.get("id") or "")
    data = (cb.get("data") or "").strip()
    msg = cb.get("message") or {}
    chat_id = str((msg.get("chat") or {}).get("id", ""))
    message_id = msg.get("message_id")

    if not data or not chat_id:
        if cb_id:
            answer_tg_callback_query(cb_id)
        return False

    if not TG_ALLOWED_CHAT_ID or chat_id != TG_ALLOWED_CHAT_ID:
        Log.warn(f"📱 攔截未授權 Telegram Callback 存取 (ChatID: {chat_id}, data: {data})")
        if cb_id:
            answer_tg_callback_query(cb_id, "⚠️ 未授權存取", show_alert=True)
        return False

    Log.ai(f"📱 TG Callback: {data}")

    if data == "music_del_ask":
        cur = music_state.get("current_song")
        if not cur or not is_music_playing():
            music_state["pending_delete_song"] = None
            if cb_id:
                answer_tg_callback_query(cb_id, "目前沒有正在播放的歌曲")
            send_tg_message(chat_id, "⚠️ 目前沒有正在播放的背景音樂，無法執行刪除。", "music")
            return True

        filename = os.path.basename(cur)
        music_state["pending_delete_song"] = cur
        if cb_id:
            answer_tg_callback_query(cb_id, "請確認是否永久刪除")
        confirm_kb = {
            "inline_keyboard": [
                [
                    {"text": "✅ 確認永久刪除", "callback_data": "music_del_confirm"},
                    {"text": "❌ 取消", "callback_data": "music_del_cancel"},
                ]
            ]
        }
        send_tg_message(
            chat_id,
            f"⚠️ 確定要永久刪除目前播放的歌曲嗎？\n\n🎵 檔名：{filename}\n\n此操作將從硬碟永久移除檔案，無法復原。",
            menu=None,
            reply_markup=confirm_kb,
        )
        return True

    if data == "music_del_confirm":
        status, result_msg = delete_current_song_cmd()
        if cb_id:
            answer_tg_callback_query(cb_id, "已永久刪除歌曲" if status == "OK" else "刪除未完成")
        if message_id is not None:
            edit_tg_message(chat_id, message_id, result_msg)
        else:
            send_tg_message(chat_id, result_msg, None)
        return True

    if data == "music_del_cancel":
        music_state["pending_delete_song"] = None
        if cb_id:
            answer_tg_callback_query(cb_id, "已取消")
        if message_id is not None:
            edit_tg_message(chat_id, message_id, "已取消刪除操作")
        else:
            send_tg_message(chat_id, "已取消刪除操作", None)
        return True

    if data == "music_next":
        _, m_msg = next_music_cmd()
        if cb_id:
            answer_tg_callback_query(cb_id, m_msg)
        send_tg_message(chat_id, f"⏭ {m_msg}", "music")
        return True

    if data == "music_prev":
        _, m_msg = prev_music_cmd()
        if cb_id:
            answer_tg_callback_query(cb_id, m_msg)
        send_tg_message(chat_id, f"⏮ {m_msg}", "music")
        return True

    if data == "music_stop" or data == "music_stop_all":
        stop_all_audio_cmd()
        if cb_id:
            answer_tg_callback_query(cb_id, "已停止音樂與音訊")
        send_tg_message(chat_id, "🛑 響鈴與音樂已全面停止。", None)
        return True

    if data == "music_vol_up":
        v_msg = adjust_volume_cmd(delta=0.25)
        if cb_id:
            answer_tg_callback_query(cb_id, v_msg)
        send_tg_message(chat_id, f"🔊 {v_msg}", "music")
        return True

    if data == "music_vol_down":
        v_msg = adjust_volume_cmd(delta=-0.25)
        if cb_id:
            answer_tg_callback_query(cb_id, v_msg)
        send_tg_message(chat_id, f"🔉 {v_msg}", "music")
        return True

    if data == "music_fav":
        status, info = mark_current_song_favorite()
        if status == "OK":
            if cb_id:
                answer_tg_callback_query(cb_id, "已加入最愛")
            send_tg_message(chat_id, f"❤️ 已將《{info}》加入最愛！\n未來洗牌時將享有 60% 的最高抽取率。", "music")
            play_tone(2000, 0.1)
        elif status == "ALREADY":
            if cb_id:
                answer_tg_callback_query(cb_id, "已在最愛清單中")
            send_tg_message(chat_id, "❤️ 這首歌已經在您的最愛清單中囉！", "music")
        elif status == "ERROR":
            if cb_id:
                answer_tg_callback_query(cb_id, "更名失敗")
            send_tg_message(chat_id, "⚠️ 實體檔案更名失敗，請檢查目錄權限。", "music")
        else:
            if cb_id:
                answer_tg_callback_query(cb_id, "目前沒有播放中的音樂")
            send_tg_message(chat_id, "⚠️ 目前沒有正在播放的背景音樂。", "music")
        return True

    if data == "img_latest":
        if not (HAS_IMAGE_VIEWER and image_viewer is not None):
            if cb_id:
                answer_tg_callback_query(cb_id, "圖片模組未就緒")
            send_tg_message(chat_id, "⚠️ 圖片顯示模組尚未就緒。", None)
            return True
        latest_list = image_viewer.list_local_images(limit=1)
        if not latest_list:
            if cb_id:
                answer_tg_callback_query(cb_id, "尚無本地照片")
            send_tg_message(
                chat_id,
                "⚠️ 目前本地 images/ 目錄尚無照片。\n💡 直接傳送照片給機器人，會自動投影至 TFT-LCD 並存入本地 images/ 目錄。",
                "images",
            )
            return True
        ok, res_msg = _project_local_image_path_to_tft(latest_list[0], duration=30.0)
        if cb_id:
            answer_tg_callback_query(cb_id, "已顯示最新本地照片" if ok else "顯示失敗")
        send_tg_message(chat_id, res_msg, "images")
        return True

    if data.startswith("img_show:") or data.startswith("img_h:"):
        target_path = _resolve_tg_image_callback_path(data)
        if target_path is None:
            if cb_id:
                answer_tg_callback_query(cb_id, "找不到該張照片")
            send_tg_message(chat_id, "⚠️ 找不到指定的本地照片，請重新開啟圖片相簿。", "images")
            return True
        ok, res_msg = _project_local_image_path_to_tft(target_path, duration=30.0)
        if cb_id:
            answer_tg_callback_query(cb_id, "已投影至 TFT-LCD" if ok else "顯示失敗")
        send_tg_message(chat_id, res_msg, "images")
        return True

    if data == "img_close":
        station_state["image_frame"] = None
        station_state["image_until"] = 0.0
        station_state["image_caption"] = ""
        station_state["mode"] = "DASHBOARD"
        if cb_id:
            answer_tg_callback_query(cb_id, "已關閉螢幕圖片")
        send_tg_message(chat_id, "✖️ 已關閉螢幕圖片，切回儀表板模式。", None)
        return True

    if data == "music_main":
        if cb_id:
            answer_tg_callback_query(cb_id, "已返回主選單")
        send_tg_message(chat_id, "🏠 已返回主選單。", "main")
        return True

    if cb_id:
        answer_tg_callback_query(cb_id)
    return False


def handle_tg_photo_message(msg: dict, chat_id=None) -> bool:
    """處理 Telegram 使用者傳送的照片：驗證權限、下載、存檔至本地 images/ 並透過 image_viewer 投影至 ST7789"""
    cid = str(chat_id if chat_id is not None else (msg or {}).get("chat", {}).get("id", ""))
    if not cid:
        return False
    if not TG_ALLOWED_CHAT_ID:
        Log.warn(f"📱 收到陌生照片訊息，請綁定 Chat ID: {cid}")
        send_tg_message(cid, f"⚠️ 系統已鎖定。請設定 TELEGRAM_ALLOWED_CHAT_ID={cid} 以解鎖。", "main")
        return False
    if cid != TG_ALLOWED_CHAT_ID:
        Log.warn(f"📱 攔截未授權 Telegram 照片存取 (ChatID: {cid})")
        return False

    photo_list = (msg or {}).get("photo")
    if not photo_list or not isinstance(photo_list, list):
        return False

    if not (HAS_IMAGE_VIEWER and image_viewer is not None):
        send_tg_message(cid, "⚠️ 圖片顯示模組尚未就緒，無法投影照片。", None)
        return False

    token = _get_tg_token()
    if not token:
        send_tg_message(cid, "⚠️ 尚未設定 Telegram Bot Token，無法下載照片。", None)
        return False

    best_photo = photo_list[-1]
    file_id = best_photo.get("file_id", "") if isinstance(best_photo, dict) else ""
    if not file_id:
        send_tg_message(cid, "⚠️ 無法取得照片檔案編號，請重新傳送。", None)
        return False

    try:
        r_meta = _tg_session.get(
            f"https://api.telegram.org/bot{token}/getFile",
            params={"file_id": file_id},
            timeout=10,
        )
        r_meta.raise_for_status()
        meta_json = r_meta.json()
        file_path = (meta_json.get("result") or {}).get("file_path", "")
        if not meta_json.get("ok") or not file_path:
            send_tg_message(cid, "⚠️ 取得 Telegram 照片路徑失敗，請稍後再試。", None)
            return False

        r_file = _tg_session.get(
            f"https://api.telegram.org/file/bot{token}/{file_path}",
            timeout=15,
        )
        r_file.raise_for_status()
        raw_bytes = r_file.content
        raw_caption = (msg or {}).get("caption", "") or ""

        width = disp.width if isinstance(getattr(disp, "width", None), int) else 240
        height = disp.height if isinstance(getattr(disp, "height", None), int) else 320
        img = image_viewer.render_image_bytes(raw_bytes, width, height)
        if img is None:
            send_tg_message(cid, "⚠️ 照片解碼或轉換失敗，請確認檔案格式後重試。", None)
            return False

        saved_path = image_viewer.save_telegram_photo(raw_bytes, caption=raw_caption)
        caption = raw_caption.strip() or "Telegram 照片"
        _project_image_to_tft(img, caption, duration=30.0)

        saved_name = saved_path.name if saved_path is not None else ""
        Log.ok(
            f"🖼️ [TG 照片投影] caption={caption!r} | 存檔={saved_name or '失敗'} | 尺寸={width}x{height} | 顯示 30.0s"
        )
        if saved_name:
            reply_msg = f"🖼️ 已投影至 TFT-LCD，並已存檔至 images/{saved_name}（顯示 30 秒）！"
        else:
            reply_msg = "🖼️ 已投影至 TFT-LCD（顯示 30 秒），但本地存檔失敗。"
        send_tg_message(cid, reply_msg, None)
        return True
    except Exception as e:
        Log.exc(f"📱 Telegram 照片下載或投影失敗: {e}")
        send_tg_message(cid, f"⚠️ 照片投影失敗：{e}", None)
        return False


def tg_polling_worker():
    offset = 0
    Log.sys("📱 Telegram 動態面板與 AGY 安全橋接已啟動...")
    while station_state["running"]:
        try:
            url = f"https://api.telegram.org/bot{TG_TOKEN}/getUpdates?timeout=10&offset={offset}"
            res = _tg_session.get(url, timeout=12).json()
            if res.get("ok"):
                for item in res["result"]:
                    offset = item["update_id"] + 1
                    if "callback_query" in item:
                        handle_tg_callback_query(item["callback_query"])
                        continue
                    msg = item.get("message", {})
                    chat_id = str(msg.get("chat", {}).get("id", ""))
                    text = (msg.get("text") or "").strip()
                    has_photo = bool(msg.get("photo"))
                    has_doc = bool(msg.get("document"))

                    if not chat_id or (not text and not has_photo and not has_doc):
                        continue
                    if not TG_ALLOWED_CHAT_ID:
                        Log.warn(f"📱 收到陌生訊息，請綁定 Chat ID: {chat_id}")
                        send_tg_message(chat_id, f"⚠️ 系統已鎖定。請設定 TELEGRAM_ALLOWED_CHAT_ID={chat_id} 以解鎖。", "main")
                        continue
                    if chat_id != TG_ALLOWED_CHAT_ID:
                        Log.warn(f"📱 攔截未授權 Telegram 存取 (ChatID: {chat_id})")
                        continue

                    if has_photo:
                        handle_tg_photo_message(msg, chat_id=chat_id)
                        continue

                    if has_doc and not text:
                        _handle_tg_knowledge_update(msg, chat_id)
                        continue

                    Log.ai(f"📱 TG 執行: {text}")

                    cmd_head = text.split(None, 1)[0].split("@")[0].lower()
                    if _handle_tg_knowledge_update(locals().get('msg') or locals().get('message') or {'text': locals().get('text', '')}, locals().get('chat_id')):
                        continue
                    elif cmd_head == "/agy":
                        parts = text.split(None, 1)
                        run_agy_task_async(chat_id, parts[1] if len(parts) > 1 else "")
                        continue
                    elif cmd_head == "/agy_status":
                        send_tg_message(chat_id, get_agy_status_text(), None)
                        continue
                    elif cmd_head == "/agy_stop":
                        stop_agy_task(chat_id)
                        continue
                    elif cmd_head == "/agy_help" or text == "🛠️ AGY 助理":
                        send_tg_message(
                            chat_id,
                            f"{get_agy_status_text()}\n\n使用方式：\n• /agy <任務>\n• /agy_status\n• /agy_stop",
                            "main"
                        )
                        continue

                    if text == "📊 系統狀態" or text == "👀 查看狀態":
                        send_tg_message(chat_id, build_system_status_report(for_voice=False), "main" if text == "📊 系統狀態" else None)
                    elif text == "💡 螢幕喚醒":
                        station_state["last_seen_ts"] = time.time()
                        set_screen_power(True)
                        station_state["mode"] = "DASHBOARD"
                        send_tg_message(chat_id, "💡 螢幕已喚醒，系統切換至儀表板模式。", "main")
                    elif text == "🎵 音樂面板":
                        _, m_msg = play_music_cmd()
                        send_tg_message(chat_id, f"🎵 {m_msg}", "music")
                    elif cmd_head == "/images" or text == "🖼️ 圖片相簿":
                        send_tg_message(chat_id, build_images_panel_text(limit=6), "images")
                    elif text == "⏱ 計時面板":
                        send_tg_message(chat_id, "⏱ 計時器管理面板\n請選擇快捷設定：", "timer")
                    elif text == "🔔 鬧鐘面板":
                        send_tg_message(chat_id, "🔔 鬧鐘管理面板\n請選擇預設鬧鐘：", "alarm")
                    elif text == "🔙 返回主選單":
                        send_tg_message(chat_id, "🏠 已返回主選單。", "main")
                    elif text == "📸 現場畫面":
                        ok, msg_res = capture_and_push_snapshot(chat_id=chat_id)
                        if not ok:
                            send_tg_message(chat_id, f"⚠️ {msg_res}", "main")
                    elif text == "🛑 停止音訊" or text == "⏹ 停止音樂":
                        stop_all_audio_cmd()
                        send_tg_message(chat_id, "🛑 響鈴與音樂已全面停止。", None)
                    elif text == "⏭ 下一首":
                        _, m_msg = next_music_cmd()
                        send_tg_message(chat_id, f"⏭ {m_msg}", "music")
                    elif text == "⏮ 上一首":
                        _, m_msg = prev_music_cmd()
                        send_tg_message(chat_id, f"⏮ {m_msg}", "music")
                    elif text == "🔊 音量加":
                        send_tg_message(chat_id, f"🔊 {adjust_volume_cmd(delta=0.25)}", "music")
                    elif text == "🔉 音量減":
                        send_tg_message(chat_id, f"🔉 {adjust_volume_cmd(delta=-0.25)}", "music")
                    elif text == "❤️ 加入最愛":
                        status, info = mark_current_song_favorite()
                        if status == "OK":
                            send_tg_message(chat_id, f"❤️ 已將《{info}》加入最愛！\n未來洗牌時將享有 60% 的最高抽取率。", "music")
                            play_tone(2000, 0.1)
                        elif status == "ALREADY":
                            send_tg_message(chat_id, "❤️ 這首歌已經在您的最愛清單中囉！", "music")
                        elif status == "ERROR":
                            send_tg_message(chat_id, "⚠️ 實體檔案更名失敗，請檢查目錄權限。", "music")
                        else:
                            send_tg_message(chat_id, "⚠️ 目前沒有正在播放的背景音樂。", "music")
                    elif text.startswith("⏱ +"):
                        m = RE_DIGITS.search(text)
                        if m:
                            val = int(m.group())
                            station_state["timers"].append({"end_time": time.time() + val * 60, "active": True})
                            send_tg_message(chat_id, f"✅ 已新增 {val} 分鐘計時器。", None)
                            speak_async(f"已透過手機新增{val}分鐘計時器。")
                    elif text == "🛑 取消計時":
                        station_state["timers"].clear()
                        if station_state.get("ringing_type") == "TIMER":
                            station_state["ringing_type"] = None
                        send_tg_message(chat_id, "🚫 所有計時器已取消。", None)
                        speak_async("已取消所有計時。")
                    elif text.startswith("🌅 設"):
                        time_str = text.split(" ")[-1]
                        station_state["alarms"].append({"time": time_str, "active": True, "triggered_today": False})
                        send_tg_message(chat_id, f"✅ 已設定 {time_str} 鬧鐘。", None)
                        speak_async(f"已透過手機設定{time_str}的鬧鐘。")
                    elif text == "🛑 取消鬧鐘":
                        station_state["alarms"].clear()
                        if station_state.get("ringing_type") == "ALARM":
                            station_state["ringing_type"] = None
                        send_tg_message(chat_id, "🚫 所有鬧鐘已取消。", None)
                        speak_async("已取消所有鬧鐘。")
                    elif cmd_head in ("/start", "/help"):
                        send_tg_message(chat_id, f"歡迎使用 AiStation Local Pro V2.10 ({OLLAMA_MODEL})！\n臺灣自然語氣核心與喚醒詞「老法師」已就緒。", "main")
                    else:
                        try_handle_image_request(text, tg_chat_id=chat_id)
        except requests.exceptions.RequestException as e:
            Log.file_warn(f"TG Polling 連線異常: {e}", throttle_key="tg_poll_net", min_interval=30.0)
            time.sleep(2)
        except Exception as e:
            Log.exc(f"TG Polling 處理例外: {e}", throttle_key="tg_poll_exc", min_interval=10.0)
            time.sleep(2)


def is_voice_authorized():
    if station_state["face_locked"]:
        return True
    if station_state["last_auth_face_ts"] > 0.0 and (time.time() - station_state["last_auth_face_ts"]) <= VOICE_AUTH_GRACE_SEC:
        return True
    return False


# ================= 全域音訊混音引擎（零配置靜音底噪最佳化） =================
class ContinuousAudioBuffer:
    def __init__(self):
        self.tts_queue = deque()
        self.music_queue = deque()
        self.lock = threading.Lock()
        self.current_tts_chunk = np.zeros((0, 2), dtype=np.int16)
        self.current_music_chunk = np.zeros((0, 2), dtype=np.int16)
        self._dither = np.random.randint(-1, 2, (4096, 2), dtype=np.int16)

    def write(self, data):
        with self.lock:
            self.tts_queue.append(data)

    def write_music(self, data):
        with self.lock:
            self.music_queue.append(data)

    def clear_music(self):
        with self.lock:
            self.music_queue.clear()
            self.current_music_chunk = np.zeros((0, 2), dtype=np.int16)

    def _read_queue(self, q, current_chunk, frames):
        out = np.zeros((frames, 2), dtype=np.int16)
        filled = 0
        while filled < frames:
            if len(current_chunk) == 0:
                if q:
                    current_chunk = q.popleft()
                else:
                    break
            take = min(frames - filled, len(current_chunk))
            out[filled:filled+take] = current_chunk[:take]
            current_chunk = current_chunk[take:]
            filled += take
        return out, current_chunk, filled

    def read(self, frames):
        with self.lock:
            out_tts, self.current_tts_chunk, filled_tts = self._read_queue(self.tts_queue, self.current_tts_chunk, frames)
            out_music, self.current_music_chunk, filled_music = self._read_queue(self.music_queue, self.current_music_chunk, frames)

        if filled_tts == 0 and filled_music == 0:
            return self._dither[:frames] if frames <= 4096 else np.zeros((frames, 2), dtype=np.int16)

        vol_ratio = station_state["volume"] / 3.0
        out_music_scaled = (out_music.astype(np.float32) * vol_ratio).astype(np.int32)
        if filled_tts > 0:
            mixed = out_tts.astype(np.int32) + (out_music_scaled // 4)
        else:
            mixed = out_music_scaled
        return np.clip(mixed, -32768, 32767).astype(np.int16)


global_out_buf = ContinuousAudioBuffer()


def audio_out_callback(outdata, frames, time_info, status):
    if status:
        Log.file_warn(f"音訊輸出狀態警示: {status}", throttle_key="audio_out_status", min_interval=10.0)
    try:
        outdata[:] = global_out_buf.read(frames)
    except Exception as e:
        outdata[:] = 0
        Log.exc(f"audio_out_callback 異常: {e}", throttle_key="audio_out_exc", min_interval=5.0, console=False)


# ================= 系統動畫與音效 =================
SLEEPY_TRANSITION_SEC = 2.0
SLEEPY_TRANSITION_FPS = 12.0


def set_screen_power(turn_on: bool):
    if turn_on and not station_state["screen_on"]:
        backlight.value = True
        station_state["screen_on"] = True
    elif not turn_on and station_state["screen_on"]:
        backlight.value = False
        station_state["screen_on"] = False


def _is_sleep_wake_triggered(baseline_seen_ts: float) -> bool:
    """檢查休眠過場期間是否出現新的互動喚醒事件"""
    return bool(
        station_state.get("speaking")
        or station_state.get("ai_busy")
        or station_state.get("waiting_command")
        or station_state.get("face_locked")
        or station_state.get("ringing_type")
        or (station_state.get("last_seen_ts", 0.0) > baseline_seen_ts)
    )


def enter_screen_sleep(disp=None, duration: float = SLEEPY_TRANSITION_SEC, fps: float = SLEEPY_TRANSITION_FPS) -> bool:
    """從亮屏準備休眠前播放 SLEEPY 過場動畫（預設 2.0s @ ~12 FPS），再關閉背光。

    若原本已處於休眠狀態直接略過；若播放期間出現互動喚醒，立即中止休眠並恢復亮屏。
    回傳 True 表示已關閉背光進入休眠，False 表示未休眠或被中止。
    """
    if not station_state.get("screen_on", False):
        return False

    baseline_seen_ts = station_state.get("last_seen_ts", 0.0)

    def _abort_and_restore() -> bool:
        backlight.value = True
        station_state["screen_on"] = True
        if station_state.get("mode") == "SPIDER":
            station_state["mode"] = "DASHBOARD"
        Log.sys("💡 休眠過場期間偵測到互動喚醒，已中止休眠並恢復亮屏。")
        return False

    if not station_state.get("running", True):
        return False
    if _is_sleep_wake_triggered(baseline_seen_ts):
        return _abort_and_restore()

    if HAS_EMOTION_DISPLAY and emotion_display is not None and disp is not None and duration > 0.0:
        width = disp.width if isinstance(getattr(disp, "width", None), int) else 240
        height = disp.height if isinstance(getattr(disp, "height", None), int) else 320
        total_steps = max(1, int(round(duration * max(1.0, fps))))
        frame_interval = duration / total_steps
        Log.ai(f"😴 [情緒表情] 閒置超時準備休眠，播放 SLEEPY 過場動畫 ({duration:.1f}s @ ~{fps:.0f} FPS)")
        start_mono = time.monotonic()
        try:
            for step in range(total_steps + 1):
                if not station_state.get("running", True) or not station_state.get("screen_on", False):
                    return False
                if _is_sleep_wake_triggered(baseline_seen_ts):
                    return _abort_and_restore()

                step_elapsed = (step / total_steps) * duration
                real_elapsed = max(0.0, time.monotonic() - start_mono)
                elapsed = 0.0 if step == 0 else min(duration, max(step_elapsed, real_elapsed))

                img = emotion_display.render_emotion_frame(
                    "SLEEPY", width, height, phase=elapsed
                )
                backlight.value = True
                try:
                    disp.image(img)
                except Exception as e:
                    Log.exc(f"TFT 螢幕 SPI 更新異常: {e}", throttle_key="tft_spi", min_interval=10.0)

                if elapsed >= duration or step >= total_steps:
                    break

                next_frame_mono = start_mono + (step + 1) * frame_interval
                sleep_sec = next_frame_mono - time.monotonic()
                if sleep_sec > 0:
                    time.sleep(sleep_sec)
        except Exception as e:
            Log.exc(f"SLEEPY 休眠過場動畫渲染異常: {e}")

    if not station_state.get("running", True):
        return False
    if _is_sleep_wake_triggered(baseline_seen_ts):
        return _abort_and_restore()
    if not station_state.get("screen_on", False):
        return False

    set_screen_power(False)
    Log.sys("🌙 螢幕已進入休眠模式（ST7789 背光已關閉）。")
    return True


def auto_select_audio_devices():
    in_dev, out_dev = None, None
    for i, dev in enumerate(sd.query_devices()):
        name = dev['name'].lower()
        if dev['max_input_channels'] > 0 and in_dev is None:
            if 'voicehat' in name or 'snd_rpi' in name:
                in_dev = i
        if dev['max_output_channels'] > 0 and out_dev is None:
            if 'usb' in name or 'xiaomi' in name or 'speaker' in name:
                out_dev = i
    if in_dev is not None:
        sd.default.device[0] = in_dev
    else:
        Log.warn("未自動配對到 I2S 麥克風 (voicehat/snd_rpi)，將沿用系統預設輸入裝置。")
    if out_dev is not None:
        sd.default.device[1] = out_dev
    else:
        Log.warn("未自動配對到 USB DAC 喇叭，將沿用系統預設輸出裝置。")


def init_display():
    spi = board.SPI()
    return st7789.ST7789(
        spi, height=320, width=240, rotation=180,
        cs=digitalio.DigitalInOut(CS_PIN),
        dc=digitalio.DigitalInOut(DC_PIN),
        rst=digitalio.DigitalInOut(RST_PIN),
        baudrate=SPI_BAUDRATE
    )


def load_fonts():
    paths = [
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    ]
    for p in paths:
        if os.path.exists(p):
            return (ImageFont.truetype(p, 24), ImageFont.truetype(p, 15), ImageFont.truetype(p, 12))
    Log.warn("找不到 CJK 字型檔，改用預設點陣字型。")
    d = ImageFont.load_default()
    return d, d, d


def play_tone(freq, duration=0.06, is_alarm=False):
    if not is_alarm and not BUZZER_UI_BEEP:
        return
    try:
        with _buzzer_lock:
            buzzer.frequency = freq
            buzzer.duty_cycle = 32768
            time.sleep(duration)
            buzzer.duty_cycle = 0
    except Exception as e:
        Log.exc(f"蜂鳴器播放異常: {e}", throttle_key="buzzer_err", min_interval=5.0)


def play_local_startup_sound():
    try:
        fs = 48000
        t = np.linspace(0, 1.5, int(fs * 1.5), False)
        wave = (
            np.sin(2*np.pi*261.63*t) + np.sin(2*np.pi*329.63*t) +
            np.sin(2*np.pi*392.00*t) + np.sin(2*np.pi*493.88*t)
        ) * 0.2
        env = np.ones_like(t)
        env[:int(fs*0.2)] = np.linspace(0, 1, int(fs*0.2))
        env[-int(fs*0.5):] = np.linspace(1, 0, int(fs*0.5))
        pcm = np.column_stack((wave * env, wave * env)).astype(np.float32)
        global_out_buf.write(np.clip(pcm * 32767, -32768, 32767).astype(np.int16))
    except Exception as e:
        Log.exc(f"開機音效播放失敗: {e}")


def play_local_shutdown_sound():
    try:
        fs = 48000
        t = np.linspace(0, 1.2, int(fs * 1.2), False)
        pitch_drop = np.linspace(1, 0.4, len(t))
        wave = (
            np.sin(2*np.pi*493.88 * pitch_drop * t) +
            np.sin(2*np.pi*392.00 * pitch_drop * t) +
            np.sin(2*np.pi*329.63 * pitch_drop * t)
        )
        env = np.ones_like(t)
        env[:int(fs*0.1)] = np.linspace(0, 1, int(fs*0.1))
        env[-int(fs*0.8):] = np.linspace(1, 0, int(fs*0.8))
        pcm = np.column_stack((wave * env * 0.2, wave * env * 0.2)).astype(np.float32)
        global_out_buf.write(np.clip(pcm * 32767, -32768, 32767).astype(np.int16))
    except Exception as e:
        Log.exc(f"關機音效播放失敗: {e}")


def play_startup_animation(disp, fonts):
    font_xl, font_md, font_sm = fonts
    Log.sys("播放核心甦醒動畫...")
    status_led_red.value = True
    cx, cy = 120, 150
    try:
        for i in range(30):
            img = Image.new("RGB", (240, 320), (5, 0, 0))
            draw = ImageDraw.Draw(img)
            t = i * 0.15
            scale = min(1.0, i / 20.0)
            for w in range(1, 5):
                r_web = (w * 25) * scale
                if r_web > 0:
                    draw.rectangle((cx-r_web, cy-r_web, cx+r_web, cy+r_web), outline=(20, 10, 10), width=1)
            for j in range(8):
                base_angle = math.radians(j * 45)
                mech_snap = math.pow(math.sin(t*5 + j*3.1), 7) if scale >= 0.6 else 0
                jx = cx + (35 + 15 * abs(mech_snap)) * scale * math.cos(base_angle)
                jy = cy + (35 + 15 * abs(mech_snap)) * scale * math.sin(base_angle)
                draw.line((cx, cy, jx, jy), fill=(80, 100, 120), width=3)
                if scale > 0.4:
                    draw.polygon([(jx-3, jy-3), (jx+3, jy-3), (jx+3, jy+3), (jx-3, jy+3)], fill=(200, 0, 0))
                    j2_angle = base_angle + (math.radians(25) if j % 2 == 0 else math.radians(-25))
                    j2_len = (40 + 25 * max(0, math.pow(math.cos(t*11 + j*4.1), 5))) * scale
                    tx, ty = jx + j2_len * math.cos(j2_angle), jy + j2_len * math.sin(j2_angle)
                    draw.line((jx, jy, tx, ty), fill=(255, 30, 30), width=2)
                    draw.ellipse((tx-2, ty-2, tx+2, ty+2), fill=(255, 255, 255))
            if scale > 0.3:
                draw.polygon([(cx, cy-12), (cx+12, cy), (cx, cy+12), (cx-12, cy)], fill=(150, 0, 0), outline=(255, 50, 50))
                draw.ellipse((cx-2, cy-2, cx+2, cy+2), fill=(255, 255, 255))
                draw.text((20, 260), "OLLAMA AI V2.10", font=font_sm, fill=(255, 50, 50))
                bar_w = int((i / 29.0) * 190)
                draw.rectangle((25, 280, 215, 285), outline=(150, 0, 0), width=1)
                draw.rectangle((25, 280, 25 + bar_w, 285), fill=(255, 0, 0))
            disp.image(img)
            time.sleep(0.04)
    except Exception as e:
        Log.exc(f"開機動畫渲染異常: {e}")
    finally:
        status_led_red.value = False


def play_shutdown_animation(disp, fonts):
    font_xl, font_md, font_sm = fonts
    Log.sys("播放核心關閉動畫...")
    status_led_red.value = True
    cx, cy = 120, 150
    try:
        for i in range(25, -1, -1):
            img = Image.new("RGB", (240, 320), (0, 0, 0))
            draw = ImageDraw.Draw(img)
            scale = i / 25.0
            r = int(50 * scale)
            if r > 0:
                draw.ellipse((cx-r, cy-r, cx+r, cy+r), outline=(int(255*scale), int(50*scale), int(50*scale)), width=2)
            draw.text((35, 260), "SYSTEM SHUTDOWN", font=font_sm, fill=(int(255*scale), int(50*scale), int(50*scale)))
            disp.image(img)
            time.sleep(0.04)
        disp.image(Image.new("RGB", (240, 320), (0, 0, 0)))
    except Exception as e:
        Log.exc(f"關機動畫渲染異常: {e}")
    finally:
        status_led_red.value = False


# ================= 鬧鐘與計時器管理員 =================
def c2n(s):
    if not s:
        return 0
    s = s.replace("半", "30").replace("兩", "2")
    if s.isdigit():
        return int(s)
    d = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9}
    if '十' in s:
        p = s.split('十')
        v1 = int(p[0]) if p[0].isdigit() else d.get(p[0], 1 if p[0] == "" else 0)
        v2 = int(p[1]) if p[1].isdigit() else d.get(p[1], 0)
        return v1 * 10 + v2
    return d.get(s, 0)


def ring_buzzer_worker(rtype):
    start_time = time.time()
    try:
        while station_state["ringing_type"] == rtype and station_state["running"]:
            if time.time() - start_time > 120.0:
                if station_state["ringing_type"] == rtype:
                    station_state["ringing_type"] = None
                break
            if rtype == "ALARM":
                for _ in range(3):
                    if station_state["ringing_type"] != rtype:
                        break
                    play_tone(2500, 0.1, is_alarm=True)
                    time.sleep(0.1)
                time.sleep(0.5)
            elif rtype == "TIMER":
                play_tone(1500, 0.3, is_alarm=True)
                time.sleep(0.7)
    except Exception as e:
        Log.exc(f"響鈴執行緒異常 ({rtype}): {e}")


def alarm_timer_daemon():
    while station_state["running"]:
        try:
            now = time.time()
            for t in station_state["timers"]:
                if t["active"] and now >= t["end_time"]:
                    t["active"] = False
                    if not station_state["ringing_type"]:
                        station_state["ringing_type"] = "TIMER"
                        threading.Thread(target=ring_buzzer_worker, args=("TIMER",), name="TimerRing", daemon=True).start()
            station_state["timers"] = [t for t in station_state["timers"] if t["active"]]

            current_hm = datetime.now().strftime("%H:%M")
            for a in station_state["alarms"]:
                if a["active"] and a["time"] == current_hm and not a.get("triggered_today"):
                    a["triggered_today"] = True
                    if not station_state["ringing_type"]:
                        station_state["ringing_type"] = "ALARM"
                        threading.Thread(target=ring_buzzer_worker, args=("ALARM",), name="AlarmRing", daemon=True).start()
                elif a["time"] != current_hm:
                    a["triggered_today"] = False
        except Exception as e:
            Log.exc(f"鬧鐘/計時守護執行緒異常: {e}", throttle_key="alarm_daemon", min_interval=10.0)
        time.sleep(1)


# ================= 進階音樂串流器 (60/40 雙軌輪盤演算法) =================
def is_music_playing() -> bool:
    return bool(
        music_state["thread"]
        and music_state["thread"].is_alive()
        and not music_state["stop_event"].is_set()
    )


def music_worker():
    mp3_dir = os.path.join(BASE_DIR, "mp3")
    if not os.path.exists(mp3_dir):
        os.makedirs(mp3_dir, exist_ok=True)

    def build_60_40_playlist():
        files = glob.glob(os.path.join(mp3_dir, "*.mp3"))
        if not files:
            return []
        favs = [f for f in files if "_FAV" in os.path.splitext(os.path.basename(f))[0].upper()]
        norms = [f for f in files if "_FAV" not in os.path.splitext(os.path.basename(f))[0].upper()]
        random.shuffle(favs)
        random.shuffle(norms)

        mixed_playlist = []
        f_idx, n_idx = 0, 0
        while f_idx < len(favs) or n_idx < len(norms):
            if f_idx < len(favs) and n_idx < len(norms):
                if random.random() < 0.60:
                    mixed_playlist.append(favs[f_idx])
                    f_idx += 1
                else:
                    mixed_playlist.append(norms[n_idx])
                    n_idx += 1
            elif f_idx < len(favs):
                mixed_playlist.append(favs[f_idx])
                f_idx += 1
            else:
                mixed_playlist.append(norms[n_idx])
                n_idx += 1
        return mixed_playlist

    music_state["playlist"] = build_60_40_playlist()
    if not music_state["playlist"]:
        Log.warn(f"mp3 目錄內找不到任何 MP3 檔案: {mp3_dir}")
        return
    music_state["idx"] = 0

    while not music_state["stop_event"].is_set():
        if music_state["idx"] >= len(music_state["playlist"]) or music_state["idx"] < 0:
            music_state["playlist"] = build_60_40_playlist()
            music_state["idx"] = 0
            if not music_state["playlist"]:
                break

        song = music_state["playlist"][music_state["idx"]]
        music_state["current_song"] = song
        music_state["idx"] += 1
        music_state["skip_event"].clear()

        stem = os.path.splitext(os.path.basename(song))[0]
        is_fav = "❤️ " if "_FAV" in stem.upper() else ""
        clean_title = stem.replace("_FAV", "").replace("_fav", "")
        Log.sys(f"🎵 背景串流: {is_fav}{clean_title}")

        if TG_ALLOWED_CHAT_ID:
            threading.Thread(
                target=send_tg_message,
                args=(TG_ALLOWED_CHAT_ID, f"🎧 現正播放：\n{is_fav}{clean_title}", "music"),
                name="TGMusicPush", daemon=True
            ).start()

        proc = None
        try:
            proc = subprocess.Popen(
                ['ffmpeg', '-i', song, '-f', 's16le', '-ar', '48000', '-ac', '2', 'pipe:1'],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
            )
            music_state["proc"] = proc
            chunk_size = 48000 * 2 * 2
            while not music_state["stop_event"].is_set() and not music_state["skip_event"].is_set():
                if len(global_out_buf.music_queue) > 3:
                    time.sleep(0.1)
                    continue
                raw = proc.stdout.read(chunk_size)
                if not raw:
                    break
                pcm = np.frombuffer(raw, dtype=np.int16).reshape(-1, 2)
                global_out_buf.write_music(pcm)
        except Exception as e:
            Log.exc(f"音樂串流錯誤 ({os.path.basename(song)}): {e}")
            time.sleep(1)
        finally:
            if proc:
                try:
                    proc.kill()
                    proc.wait(timeout=1)
                except Exception:
                    pass
            music_state["proc"] = None


def play_music_cmd():
    if is_music_playing():
        return True, "音樂已經在播放中。"
    mp3_dir = os.path.join(BASE_DIR, "mp3")
    if not glob.glob(os.path.join(mp3_dir, "*.mp3")):
        Log.warn(f"mp3 目錄內找不到任何 MP3 檔案: {mp3_dir}")
        return False, "音樂資料夾內目前沒有 MP3 檔案。"
    music_state["stop_event"].clear()
    music_state["skip_event"].clear()
    music_state["thread"] = threading.Thread(target=music_worker, name="MusicWorker", daemon=True)
    music_state["thread"].start()
    return True, "為您隨機播放音樂。"


def stop_music_cmd() -> bool:
    was_playing = is_music_playing()
    music_state["stop_event"].set()
    music_state["skip_event"].set()
    if music_state["proc"]:
        try:
            music_state["proc"].kill()
        except Exception:
            pass
    global_out_buf.clear_music()
    if was_playing:
        Log.sys("🛑 音樂已停止")
    return was_playing


def next_music_cmd():
    if not is_music_playing():
        return False, "目前沒有播放中的音樂。"
    music_state["skip_event"].set()
    if music_state["proc"]:
        try:
            music_state["proc"].kill()
        except Exception:
            pass
    global_out_buf.clear_music()
    play_tone(1800, 0.05)
    return True, "切換至下一首。"


def prev_music_cmd():
    if not is_music_playing():
        return False, "目前沒有播放中的音樂。"
    music_state["idx"] = max(0, music_state["idx"] - 2)
    music_state["skip_event"].set()
    if music_state["proc"]:
        try:
            music_state["proc"].kill()
        except Exception:
            pass
    global_out_buf.clear_music()
    play_tone(1500, 0.05)
    return True, "切換至上一首。"


# ================= 視覺與相機引擎 =================
def init_face_models_and_db():
    yunet_path = os.path.join(BASE_DIR, YUNET_MODEL)
    sface_path = os.path.join(BASE_DIR, SFACE_MODEL)
    if not os.path.exists(yunet_path):
        urllib.request.urlretrieve(
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            yunet_path
        )
    if not os.path.exists(sface_path):
        urllib.request.urlretrieve(
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            sface_path
        )
    detector = cv2.FaceDetectorYN.create(yunet_path, "", (640, 480), score_threshold=0.55, nms_threshold=0.3, top_k=5000)
    recognizer = cv2.FaceRecognizerSF.create(sface_path, "")
    known_db = {}
    dataset_dir = os.path.join(BASE_DIR, "dataset")
    if os.path.exists(dataset_dir):
        for person_name in sorted(os.listdir(dataset_dir)):
            p_dir = os.path.join(dataset_dir, person_name)
            if os.path.isdir(p_dir):
                norm_feats = []
                for img_path in sorted(glob.glob(os.path.join(p_dir, "*.jpg"))):
                    try:
                        img_bgr = cv2.imread(img_path)
                        if img_bgr is None:
                            continue
                        detector.setInputSize((img_bgr.shape[1], img_bgr.shape[0]))
                        _, faces = detector.detect(img_bgr)
                        if faces is not None and len(faces) > 0:
                            best_face = max(faces, key=lambda f: f[2] * f[3])
                            aligned = recognizer.alignCrop(img_bgr, best_face)
                            feat = recognizer.feature(aligned).flatten()
                            norm_feats.append(feat / (np.linalg.norm(feat) + 1e-8))
                    except Exception as e:
                        Log.exc(f"處理人臉樣本失敗 ({img_path}): {e}")
                if norm_feats:
                    mean_vec = np.mean(norm_feats, axis=0)
                    known_db[person_name] = {
                        "samples": norm_feats,
                        "centroid": mean_vec / (np.linalg.norm(mean_vec) + 1e-8)
                    }
                    station_state["auth_user"] = person_name
    detector.setInputSize((640, 480))
    return detector, recognizer, known_db


def camera_daemon(picam_instance):
    Log.sys("📷 相機背景取像執行緒已啟動")
    while station_state["running"]:
        try:
            raw = picam_instance.capture_array()
            station_state["latest_frame_rgb"] = cv2.rotate(raw, cv2.ROTATE_180)
            station_state["latest_frame_ts"] = time.time()
            if not station_state["screen_on"]:
                time.sleep(0.15)
        except Exception as e:
            Log.exc(f"相機模組無回應: {e}", throttle_key="cam_daemon", min_interval=10.0)
            time.sleep(2)


def verify_face_identity(frame_bgr, faces, recognizer, db):
    if faces is None or len(faces) == 0:
        return False, "無目標", 0.0, 0.0, None
    face_box = max(faces, key=lambda f: f[2] * f[3])
    fx, fy, fw, fh = face_box[0:4].astype(int)
    if fw < 60 or fh < 60:
        return False, "距離過遠", 0.0, 0.0, (fx, fy, fw, fh)
    if not db:
        return True, "劉老師", float(face_box[14]), min(99.9, float(face_box[14]) * 100.0), (fx, fy, fw, fh)

    try:
        aligned = recognizer.alignCrop(frame_bgr, face_box)
        feat_norm = recognizer.feature(aligned).flatten()
        feat_norm /= (np.linalg.norm(feat_norm) + 1e-8)
        best_score, best_name = 0.0, "訪客"
        for name, data in db.items():
            scores = [float(np.dot(feat_norm, ref)) for ref in data["samples"]]
            scores.sort(reverse=True)
            final_score = (np.mean(scores[:min(2, len(scores))]) * 0.6) + (float(np.dot(feat_norm, data["centroid"])) * 0.4)
            if final_score > best_score:
                best_score, best_name = final_score, name

        pct = (
            0.0 if best_score <= 0 else
            min(99.9, 60.0 + ((best_score - station_state["sim_threshold"]) / max(0.01, (0.72 - station_state["sim_threshold"]))) * 39.9)
            if best_score >= station_state["sim_threshold"] else
            max(0.0, (best_score / max(0.01, station_state["sim_threshold"])) * 59.9)
        )
        return (
            (best_score >= station_state["sim_threshold"]),
            best_name if (best_score >= station_state["sim_threshold"]) else "未認證",
            best_score, pct, (fx, fy, fw, fh)
        )
    except Exception as e:
        Log.exc(f"verify_face_identity 異常: {e}", throttle_key="face_verify", min_interval=10.0, console=False)
        return False, "解析錯誤", 0.0, 0.0, None


# ================= 三級離線容錯 TTS（內嵌 Edge-TTS 加速 + 靜音裁切 + LRU 快取） =================
def apply_audio_mastering(float_mono, fs=48000):
    float_mono = float_mono - np.mean(float_mono)
    max_amp = np.max(np.abs(float_mono))
    if max_amp > 1e-5:
        float_mono = (float_mono / max_amp) * 0.9
    # 自動裁切頭尾多餘靜音（保留約 25ms 緩衝），讓句與句銜接更像真人
    nz = np.flatnonzero(np.abs(float_mono) > 0.008)
    if len(nz) > 0:
        pad = int(fs * 0.025)
        float_mono = float_mono[max(0, nz[0] - pad):min(len(float_mono), nz[-1] + pad)]
    float_mono = np.tanh(float_mono * station_state["volume"]) * 0.98
    fade_len = int(fs * 0.015)
    if len(float_mono) > fade_len * 2:
        float_mono[:fade_len] *= np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        float_mono[-fade_len:] *= np.linspace(1.0, 0.0, fade_len, dtype=np.float32)
    int16_mono = np.clip(float_mono * 32767, -32768, 32767).astype(np.int16)
    return np.column_stack((int16_mono, int16_mono)), float_mono


async def _collect_edge_mp3(clean_text: str) -> bytes:
    comm = edge_tts.Communicate(clean_text, voice=EDGE_TTS_VOICE, rate=EDGE_TTS_RATE)
    chunks = []
    async for chunk in comm.stream():
        if chunk.get("type") == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


def _tts_via_edge(clean_text: str):
    if HAS_TTS_ENGINE:
        pcm = tts_engine.synthesize_edge_pcm(clean_text)
        if pcm:
            return pcm
    # 優先使用 Python 內嵌 edge_tts（省去每次開啟 CLI 子程序的 ~0.8s 延遲）
    if HAS_EDGE_TTS_LIB:
        p_ff = None
        try:
            mp3_bytes = asyncio.run(asyncio.wait_for(_collect_edge_mp3(clean_text), timeout=2.5))
            if mp3_bytes:
                p_ff = subprocess.Popen(
                    ['ffmpeg', '-probesize', '32', '-analyzeduration', '0', '-i', 'pipe:0',
                     '-f', 'f32le', '-ar', '48000', '-ac', '1', 'pipe:1'],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
                )
                pcm_raw, _ = p_ff.communicate(input=mp3_bytes, timeout=4)
                return pcm_raw or None
        except Exception as e:
            Log.file_warn(f"Edge-TTS 內嵌合成逾時/失敗，降級本機引擎: {e}", throttle_key="edge_lib_err", min_interval=10.0)
            return None
        finally:
            if p_ff:
                try:
                    p_ff.kill()
                    p_ff.wait(timeout=1)
                except Exception:
                    pass

    # 備援：透過 CLI 呼叫 edge-tts
    p1 = p2 = None
    try:
        p1 = subprocess.Popen(
            ['edge-tts', '--voice', EDGE_TTS_VOICE, f'--rate={EDGE_TTS_RATE}', '--text', clean_text],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        p2 = subprocess.Popen(
            ['ffmpeg', '-i', 'pipe:0', '-f', 'f32le', '-ar', '48000', '-ac', '1', 'pipe:1'],
            stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        p1.stdout.close()
        pcm_raw, _ = p2.communicate(timeout=10)
        return pcm_raw or None
    except Exception:
        return None
    finally:
        for p in (p1, p2):
            if p:
                try:
                    p.kill()
                    p.wait(timeout=1)
                except Exception:
                    pass


def _tts_via_piper(clean_text: str):
    piper_bin = shutil.which("piper")
    if not piper_bin or not os.path.exists(PIPER_MODEL_PATH):
        return None
    p1 = p2 = None
    try:
        p1 = subprocess.Popen(
            [piper_bin, '--model', PIPER_MODEL_PATH, '--output-raw'],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        p2 = subprocess.Popen(
            ['ffmpeg', '-f', 's16le', '-ar', '22050', '-ac', '1', '-i', 'pipe:0',
             '-f', 'f32le', '-ar', '48000', '-ac', '1', 'pipe:1'],
            stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        p1.stdout.close()
        p1.stdin.write((clean_text + "\n").encode("utf-8"))
        p1.stdin.close()
        pcm_raw, _ = p2.communicate(timeout=10)
        return pcm_raw or None
    except Exception as e:
        Log.file_warn(f"Piper 離線合成失敗: {e}", throttle_key="piper_err", min_interval=30.0)
        return None
    finally:
        for p in (p1, p2):
            if p:
                try:
                    p.kill()
                    p.wait(timeout=1)
                except Exception:
                    pass


def _tts_via_espeak(clean_text: str):
    espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
    if not espeak_bin:
        return None
    p1 = p2 = None
    try:
        p1 = subprocess.Popen(
            [espeak_bin, '-v', 'zh-cmn', '-s', '165', '--stdout', clean_text],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        p2 = subprocess.Popen(
            ['ffmpeg', '-i', 'pipe:0', '-f', 'f32le', '-ar', '48000', '-ac', '1', 'pipe:1'],
            stdin=p1.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
        )
        p1.stdout.close()
        pcm_raw, _ = p2.communicate(timeout=8)
        return pcm_raw or None
    except Exception:
        return None
    finally:
        for p in (p1, p2):
            if p:
                try:
                    p.kill()
                    p.wait(timeout=1)
                except Exception:
                    pass


def synthesize_tts_to_memory(text):
    clean_text = text.replace('\n', '').strip()
    if len([c for c in clean_text if c.isalnum()]) == 0:
        return None
    with tts_cache_lock:
        if clean_text in tts_audio_cache:
            tts_audio_cache.move_to_end(clean_text)
            return tts_audio_cache[clean_text]

    t_tts = time.time()
    pcm_raw = None
    used_engine = "none"
    if TTS_ENGINE == "offline":
        pcm_raw = _tts_via_piper(clean_text)
        used_engine = "piper" if pcm_raw else "espeak"
        if not pcm_raw:
            pcm_raw = _tts_via_espeak(clean_text)
    elif TTS_ENGINE == "edge":
        pcm_raw = _tts_via_edge(clean_text)
        used_engine = "edge"
    else:
        if station_state.get("net_ok", True):
            pcm_raw = _tts_via_edge(clean_text)
            if pcm_raw:
                used_engine = "edge"
        if not pcm_raw:
            pcm_raw = _tts_via_piper(clean_text)
            used_engine = "piper" if pcm_raw else "espeak"
            if not pcm_raw:
                pcm_raw = _tts_via_espeak(clean_text)

    if not pcm_raw:
        Log.file_warn(f"TTS 全部引擎皆無音訊輸出 ({clean_text[:20]})", throttle_key="tts_empty", min_interval=10.0)
        return None

    float_mono = np.frombuffer(pcm_raw, dtype=np.float32)
    if len(float_mono) == 0:
        return None
    stereo_int16, mastered_float = apply_audio_mastering(float_mono, 48000)

    step = 1024
    max_prof = np.full(64, 1e-5, dtype=np.float32)
    for i in range(0, len(mastered_float) - step, step):
        fft_r = np.abs(np.fft.rfft(mastered_float[i:i+step] * PRECOMP_HANNING_1024))[2:194]
        if len(fft_r) == 192:
            max_prof = np.maximum(max_prof, fft_r.reshape(64, 3).mean(axis=1))

    bundle = (stereo_int16, mastered_float, np.maximum(max_prof, np.max(max_prof) * 0.05))
    Log.sys(f"🔊 [TTS 合成完成:{used_engine}] 耗時 {(time.time() - t_tts):.2f}s | 字數={len(clean_text)}")
    with tts_cache_lock:
        while len(tts_audio_cache) >= TTS_CACHE_MAX:
            tts_audio_cache.popitem(last=False)
        tts_audio_cache[clean_text] = bundle
    return bundle


def refresh_precomputed_briefings():
    def _bg_build():
        try:
            precomputed_briefings["thinking"] = synthesize_tts_to_memory("思考中...")
            precomputed_briefings["prompt"] = synthesize_tts_to_memory("我在，請說出指令或問題。")
            precomputed_briefings["searching"] = synthesize_tts_to_memory("好，我幫您查一下。")
        except Exception as e:
            Log.exc(f"預快取語音建置失敗: {e}")
    threading.Thread(target=_bg_build, name="TTSPreload", daemon=True).start()


def warmup_ollama_async():
    """開機背景熱預載模型進記憶體，消除首次提問 5-6 秒冷啟動延遲"""
    def _warm():
        try:
            payload = {
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "keep_alive": OLLAMA_KEEP_ALIVE,
                "options": {"num_predict": 1, "num_ctx": OLLAMA_NUM_CTX, "num_thread": OLLAMA_NUM_THREADS},
            }
            r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=(2.0, 25.0))
            if r.ok:
                station_state["ollama_ok"] = True
                Log.ok(f"🔥 Ollama 模型熱預載完成 ({OLLAMA_MODEL}, keep_alive={OLLAMA_KEEP_ALIVE})")
        except Exception as e:
            Log.file_warn(f"Ollama 熱預載略過: {e}")
    threading.Thread(target=_warm, name="OllamaWarmup", daemon=True).start()


def _play_bundle_blocking(bundle):
    stereo_int16, mastered_float, safe_prof = bundle
    vol_ratio = station_state["volume"] / 3.0
    play_pcm = np.clip(stereo_int16 * vol_ratio, -32768, 32767).astype(np.int16) if vol_ratio != 1.0 else stereo_int16
    global_out_buf.write(play_pcm)

    start_t = time.time()
    dur = len(mastered_float) / 48000.0
    while time.time() - start_t <= dur and station_state["running"]:
        idx = int((time.time() - start_t) * 48000)
        chunk = mastered_float[idx:idx+1024]
        if len(chunk) == 1024:
            fft_r = np.abs(np.fft.rfft(chunk * PRECOMP_HANNING_1024))[2:194]
            if len(fft_r) == 192:
                b = fft_r.reshape(64, 3).mean(axis=1)
                station_state["fft"] = station_state["fft"] * 0.65 + np.clip((b / safe_prof) * 100.0 * vol_ratio, 0, 110) * 0.35
        time.sleep(0.025)



# ================= TFT 智慧圖文簡報頁 (INFO_CARD) 工具 =================
INFO_CARD_THEMES = {
    "WEATHER": ("即時氣象簡報", (0, 135, 210), (120, 230, 255), (10, 24, 42)),
    "TRAFFIC": ("即時路況情報", (205, 105, 0), (255, 210, 110), (36, 20, 10)),
    "FINANCE": ("財經新聞快訊", (0, 145, 90),  (120, 255, 185), (10, 32, 22)),
    "SYSTEM":  ("系統控制簡報", (115, 65, 200), (210, 175, 255), (24, 14, 40)),
    "AI":      ("老法師 智慧回覆", (0, 130, 155), (110, 245, 255), (10, 22, 32)),
}
_CARD_SKIP_PHRASES = ("思考中...", "我在，請說出指令或問題。", "好，我幫您查一下。", "已取消。")


def _classify_info_card(text: str):
    t = text or ""
    if any(k in t for k in ("氣溫", "天氣", "濕度", "降雨", "AQI", "空品", "PM2.5", "晴朗", "多雲", "有雨")):
        return "WEATHER", INFO_CARD_THEMES["WEATHER"][0]
    if any(k in t for k in ("國道", "高速", "路況", "塞車", "車流", "交通", "北上", "南下")):
        return "TRAFFIC", INFO_CARD_THEMES["TRAFFIC"][0]
    if any(k in t for k in ("股價", "大盤", "指數", "台積電", "漲", "跌", "新聞", "收盤")):
        return "FINANCE", INFO_CARD_THEMES["FINANCE"][0]
    if any(k in t for k in ("計時", "鬧鐘", "音量", "音樂", "主機", "Ping", "CPU", "AGY", "記憶")):
        return "SYSTEM", INFO_CARD_THEMES["SYSTEM"][0]
    return "AI", INFO_CARD_THEMES["AI"][0]


def _wrap_text_for_tft(text: str, font, max_width: int = 204, max_lines: int = 9):
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return []
    lines, cur = [], ""
    for ch in clean:
        cand = cur + ch
        try:
            w = font.getlength(cand) if hasattr(font, "getlength") else len(cand) * 14
        except Exception:
            w = len(cand) * 14
        if w > max_width and cur:
            lines.append(cur)
            cur = ch
            if len(lines) >= max_lines:
                break
        else:
            cur = cand
    if cur and len(lines) < max_lines:
        lines.append(cur)
    elif len(lines) == max_lines and cur:
        lines[-1] = lines[-1][:-1] + "…"
    return lines


def _draw_card_icon(draw, theme: str, x: int, y: int, accent):
    if theme == "WEATHER":
        draw.ellipse((x + 2, y + 2, x + 14, y + 14), fill=(255, 220, 70))
        draw.ellipse((x + 8, y + 10, x + 22, y + 20), fill=(235, 245, 255))
        draw.ellipse((x + 14, y + 7, x + 25, y + 19), fill=(235, 245, 255))
    elif theme == "TRAFFIC":
        draw.polygon([(x + 6, y + 2), (x + 18, y + 2), (x + 24, y + 22), (x, y + 22)], fill=(70, 75, 85), outline=accent)
        draw.line((x + 12, y + 4, x + 12, y + 9), fill=(255, 230, 90), width=2)
        draw.line((x + 12, y + 13, x + 12, y + 19), fill=(255, 230, 90), width=2)
    elif theme == "FINANCE":
        draw.line((x + 2, y + 19, x + 8, y + 12, x + 14, y + 15, x + 22, y + 5), fill=(110, 255, 165), width=2)
        draw.ellipse((x + 20, y + 3, x + 24, y + 7), fill=(255, 230, 90))
    elif theme == "SYSTEM":
        draw.rectangle((x + 5, y + 5, x + 19, y + 19), outline=accent, width=2)
        draw.rectangle((x + 9, y + 9, x + 15, y + 15), fill=accent)
    else:
        cx, cy = x + 12, y + 12
        draw.polygon([(cx, cy - 10), (cx + 4, cy - 4), (cx + 10, cy), (cx + 4, cy + 4),
                      (cx, cy + 10), (cx - 4, cy + 4), (cx - 10, cy), (cx - 4, cy - 4)], fill=accent)
        draw.ellipse((cx - 3, cy - 3, cx + 3, cy + 3), fill=(255, 255, 255))


def _calc_emotion_hold_sec(reply_text: str) -> float:
    """依回覆字數計算動態表情維持秒數（6.5 ~ 14.0 秒）"""
    return min(14.0, max(6.5, 5.5 + len((reply_text or "").strip()) * 0.14))


def _apply_reply_display(reply_text: str, user_text: str = ""):
    """取得回覆後、準備顯示 INFO_CARD 前判讀情緒：命中則切換至 EMOTION 取代文字卡片"""
    clean_t = (reply_text or "").strip()
    skip = (not clean_t) or (clean_t in _CARD_SKIP_PHRASES)
    emo = None
    if HAS_EMOTION_DISPLAY and not skip:
        emo = emotion_display.detect_emotion(user_text or "", clean_t)
    if emo:
        now_ts = time.time()
        emo_hold = _calc_emotion_hold_sec(clean_t)
        station_state["emotion"] = emo
        station_state["emotion_start_ts"] = now_ts
        station_state["emotion_until"] = now_ts + emo_hold
        station_state["card_hold_until"] = 0.0
        station_state["mode"] = "EMOTION"
        Log.ai(f"🎭 [情緒表情] 命中 {emo}（維持 {emo_hold:.1f}s），以動態表情取代 INFO_CARD")
        return "EMOTION", emo

    station_state["emotion"] = None
    station_state["emotion_start_ts"] = 0.0
    station_state["emotion_until"] = 0.0
    use_card = bool(not skip and len(clean_t) >= 8)
    if use_card:
        theme, title = _classify_info_card(clean_t)
        station_state["card_theme"] = theme
        station_state["card_title"] = title
        station_state["card_text"] = clean_t
        station_state["card_hold_until"] = 0.0
        station_state["mode"] = "INFO_CARD"
        return "INFO_CARD", None

    station_state["mode"] = "RADAR"
    return "RADAR", None


def speak_async(text, prebuilt_key=None, bypass_lock=False, user_text=None, preserve_display=False):
    if station_state["speaking"] and not bypass_lock:
        return

    def _worker():
        clean_t = (text or "").strip()
        try:
            _tts_abort_event.clear()
            station_state["speaking"] = True
            status_led_blue.value = True
            set_screen_power(True)
            if preserve_display:
                disp_mode = station_state.get("mode", "DASHBOARD")
            else:
                disp_mode, _ = _apply_reply_display(clean_t, user_text or "")
            if text:
                Log.ai(f"🗣️ 播報: 「{text}」")

            if prebuilt_key:
                bundle = precomputed_briefings.get(prebuilt_key)
                if bundle is not None:
                    _play_bundle_blocking(bundle)
            elif HAS_TTS_ENGINE:
                segments = tts_engine.split_sentences(clean_t)
                seg_q = queue.Queue(maxsize=2)
                def _prefetch():
                    for seg in segments:
                        seg_q.put(synthesize_tts_to_memory(seg))
                    seg_q.put(None)
                threading.Thread(target=_prefetch, daemon=True).start()
                while True:
                    b = seg_q.get()
                    if b is None or _tts_abort_event.is_set():
                        break
                    _play_bundle_blocking(b)
            else:
                bundle = synthesize_tts_to_memory(text)
                if bundle is not None:
                    _play_bundle_blocking(bundle)
            station_state["fft"].fill(0.0)
            if preserve_display or disp_mode == "EMOTION":
                pass
            elif disp_mode == "INFO_CARD":
                hold_sec = min(7.0, max(3.5, len(clean_t) * 0.06))
                station_state["card_hold_total"] = hold_sec
                station_state["card_hold_until"] = time.time() + hold_sec
            else:
                station_state["mode"] = "DASHBOARD"
            time.sleep(0.25)
        except Exception as e:
            Log.exc(f"TTS 播報執行緒異常: {e}")
        finally:
            station_state["speaking"] = False
            try:
                status_led_blue.value = False
            except Exception:
                pass

    threading.Thread(target=_worker, name="TTSSpeak", daemon=True).start()



def read_local_env_sensor():
    """自動偵測並讀取 I2C (0x38) AHT10/AHT20 室內溫濕度感測器；未接硬體時靜默回傳 (None, None)"""
    try:
        import smbus2
        with smbus2.SMBus(1) as bus:
            bus.write_i2c_block_data(0x38, 0xAC, [0x33, 0x00])
            time.sleep(0.08)
            data = bus.read_i2c_block_data(0x38, 0x00, 6)
            hum = ((data[1] << 12) | (data[2] << 4) | (data[3] >> 4)) * 100.0 / 1048576.0
            temp = (((data[3] & 0x0F) << 16) | (data[4] << 8) | data[5]) * 200.0 / 1048576.0 - 50.0
            return round(temp, 1), round(hum, 1)
    except Exception:
        return None, None


def update_host_telemetry():
    """採集樹莓派 CPU 溫度/負載、記憶體、硬碟、開機時間、區域 IP 與板載感測器"""
    try:
        with open("/sys/class/thermal/thermal_zone0/temp", "r", encoding="utf-8") as f:
            station_state["cpu_temp"] = float(f.read()) / 1000.0
    except Exception:
        pass
    try:
        station_state["cpu_load"] = float(os.getloadavg()[0])
    except Exception:
        pass
    try:
        mem_info = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:"):
                    mem_info[parts[0]] = int(parts[1])
        total_kb = mem_info.get("MemTotal:", 0)
        avail_kb = mem_info.get("MemAvailable:", 0)
        if total_kb > 0:
            used_kb = max(0, total_kb - avail_kb)
            station_state["mem_total_gb"] = total_kb / (1024 * 1024)
            station_state["mem_used_gb"] = used_kb / (1024 * 1024)
            station_state["mem_pct"] = (used_kb / total_kb) * 100.0
    except Exception:
        pass
    try:
        du = shutil.disk_usage("/")
        if du.total > 0:
            station_state["disk_total_gb"] = du.total / (1024 ** 3)
            station_state["disk_used_gb"] = du.used / (1024 ** 3)
            station_state["disk_pct"] = (du.used / du.total) * 100.0
    except Exception:
        pass
    try:
        with open("/proc/uptime", "r", encoding="utf-8") as f:
            up_sec = int(float(f.read().split()[0]))
        days, rem = divmod(up_sec, 86400)
        hrs, rem = divmod(rem, 3600)
        mins = rem // 60
        station_state["uptime_str"] = f"{days}天{hrs}小時" if days > 0 else f"{hrs}小時{mins}分"
    except Exception:
        pass
    try:
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            station_state["ip_addr"] = s.getsockname()[0]
    except Exception:
        pass
    t_in, h_in = read_local_env_sensor()
    if t_in is not None:
        station_state["indoor_temp"] = t_in
        station_state["indoor_hum"] = h_in


def weather_and_net_worker():
    last_weather_success = 0.0
    last_aqi_success = 0.0
    while station_state["running"]:
        now = time.time()
        if now - last_weather_success >= 600.0:
            try:
                url = (
                    f"https://api.open-meteo.com/v1/forecast?latitude={NEIHU_LAT}&longitude={NEIHU_LON}"
                    "&current=temperature_2m,relative_humidity_2m,precipitation_probability,weather_code&timezone=Asia%2FTaipei"
                )
                curr = requests.get(url, timeout=6).json().get("current", {})
                if "temperature_2m" in curr:
                    station_state["temp"] = f"{float(curr['temperature_2m']):.1f}"
                    station_state["hum"] = f"{int(curr.get('relative_humidity_2m', 0))}"
                    station_state["pop"] = f"{int(curr.get('precipitation_probability', 0))}"
                    w = int(curr.get("weather_code", 0))
                    station_state["weather_desc"] = "晴朗" if w == 0 else "多雲" if w <= 3 else "有雨" if w >= 51 else "陰天"
                    station_state["env_updated_at"] = datetime.now().strftime("%H:%M")
                    last_weather_success = now
            except Exception as e:
                Log.file_warn(f"氣象資料更新失敗: {e}", throttle_key="weather_err", min_interval=60.0)

        if now - last_aqi_success >= 1800.0:
            if fetch_moenv_aqi():
                last_aqi_success = now

        try:
            res = subprocess.run(["ping", "-c", "1", "-W", "1", "8.8.8.8"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            station_state["net_ok"] = (res.returncode == 0)
            station_state["ping_ms"] = f"{float(res.stdout.split('time=')[1].split(' ')[0]):.0f}" if station_state["net_ok"] else "ERR"
        except Exception:
            station_state["net_ok"] = False

        try:
            r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=1.5)
            station_state["ollama_ok"] = bool(r.ok)
        except Exception:
            station_state["ollama_ok"] = False

        update_host_telemetry()
        time.sleep(10)


# ================= 地端 Ollama 多輪智慧對話（KV-Cache 優化 + FastSearch + 完整語意切句） =================
def _strip_think_stream(chunk: str, state: dict) -> str:
    text = state.get("carry", "") + (chunk or "")
    state["carry"] = ""
    out, i = [], 0
    while i < len(text):
        if not state["in_think"]:
            idx = text.find("<think>", i)
            if idx == -1:
                tail_keep = 0
                for k in range(1, min(7, len(text) - i + 1)):
                    if "<think>".startswith(text[len(text) - k:]):
                        tail_keep = k
                        break
                out.append(text[i:len(text) - tail_keep if tail_keep else len(text)])
                if tail_keep:
                    state["carry"] = text[len(text) - tail_keep:]
                break
            out.append(text[i:idx])
            state["in_think"] = True
            i = idx + len("<think>")
        else:
            end_idx = text.find("</think>", i)
            if end_idx == -1:
                state["carry"] = text[i:]
                break
            state["in_think"] = False
            i = end_idx + len("</think>")
    return "".join(out)


def _build_ollama_system_prompt() -> str:
    """固定人設與規則置頂、動態主機遙測與感測器數值置底，最大化命中 Ollama 前綴 KV-Cache"""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    wd = ("一", "二", "三", "四", "五", "六", "日")[datetime.now().weekday()]
    aqi_info = (
        f"，空品{station_state['aqi_station']}站 AQI {station_state['aqi']}({station_state['aqi_status']})"
        if station_state["aqi"] != "--" else ""
    )
    indoor_str = (
        f"室內感測器 溫度{station_state['indoor_temp']}度 濕度{station_state['indoor_hum']}%；"
        if station_state.get("indoor_temp") is not None else ""
    )
    host_str = (
        f"本機Pi5B CPU {station_state['cpu_temp']:.1f}度 負載{station_state['cpu_load']:.2f} "
        f"記憶體{station_state['mem_pct']:.0f}%({station_state['mem_used_gb']:.1f}/{station_state['mem_total_gb']:.1f}GB) "
        f"硬碟{station_state['disk_pct']:.0f}% 開機{station_state['uptime_str']} IP {station_state['ip_addr']} Ping {station_state['ping_ms']}ms"
    )
    return (
        f"你是劉老師的專屬地端 AI 語音助理「老法師」。"
        f"請一律使用臺灣繁體中文自然口語回答，絕對不要使用 Markdown 符號、星號或思考標籤，"
        f"不要重複使用者的問題，直接給出重點答案，避免『運行』、『通過』等書面詞彙，回答精煉控制在 {OLLAMA_MAX_REPLY_CHARS} 字以內。"
        f"凡詢問本機硬體狀態、室內溫濕度或目前設定，請直接依據下方即時資料回答，絕不向外搜尋。"
        f"\n[即時狀態] 時間 {now_str} 星期{wd}；{indoor_str}室外內湖{station_state['weather_desc']} {station_state['temp']}度 濕度{station_state['hum']}% 降雨{station_state['pop']}%{aqi_info}；{host_str}。"
    )


_FORCE_WEB_PREFIXES = (
    "幫我上網查一下", "幫我上網查", "幫我上網搜尋", "幫我上網搜",
    "請上網查一下", "請上網查", "請上網搜尋", "上網查一下", "上網查",
    "上網搜尋", "上網搜", "網路搜尋", "網路查詢", "幫我搜尋一下", "幫我搜尋", "搜尋一下", "搜尋",
)


def _extract_force_web_query(user_text: str) -> str:
    """若語句包含明確聯網指令，剝除前綴並回傳純搜尋關鍵字；否則回傳空字串"""
    t = (user_text or "").strip(" 。，！？?!")
    for pfx in _FORCE_WEB_PREFIXES:
        if t.startswith(pfx):
            q = t[len(pfx):].strip(" ：:，,。")
            return q if len(q) >= 2 else t
    if any(k in t for k in ("上網查", "上網搜", "上網搜尋", "網路搜尋")):
        cleaned = re.sub(r"(請|幫我)?(上網查詢|上網查一下|上網查|上網搜尋|上網搜|網路搜尋)", "", t).strip(" ：:，,。")
        return cleaned if len(cleaned) >= 2 else t
    return ""


_LOCAL_OR_CHAT_KEYWORDS = (
    "cpu", "gpu", "記憶體", "硬碟", "溫度", "濕度", "室內", "樹莓派", "ip", "主機",
    "系統狀態", "開機", "幾點", "星期幾", "幾月幾號", "日期", "鬧鐘", "計時", "音樂",
    "音量", "你好", "哈囉", "早安", "晚安", "謝謝", "感謝", "你是誰", "你叫什麼",
    "講個笑話", "寫一首詩", "翻譯", "幫我寫", "程式碼", "python",
)

_FACTUAL_INTERROGATIVES = (
    "誰", "哪位", "哪裡", "哪個", "什麼", "多少", "幾", "何時", "為什麼", "為何",
    "上一任", "前任", "現任", "歷任", "最新", "今年", "去年", "目前", "現在",
    "介紹", "是什麼", "在哪", "怎麼去", "差別", "比較", "評價", "價格", "規則",
)


def _should_auto_web_search(user_text: str) -> bool:
    """通用事實自動聯網判斷：排除本機遙測與純閒聊後，所有事實疑問句一律上網查證"""
    t = (user_text or "").strip().lower()
    if len(t) < 4:
        return False
    if any(k in t for k in _LOCAL_OR_CHAT_KEYWORDS):
        return False
    if any(k in t for k in _FACTUAL_INTERROGATIVES) or t.endswith("?") or t.endswith("？"):
        return True
    return False


_TIME_RELATIVE_SEARCH_HINTS = ("現任", "上一任", "前任", "目前", "現在", "最新", "今年")
_EXTERNAL_FACT_OVERRIDE_HINTS = (
    "現任", "上一任", "前任", "歷任", "總統", "首相", "總理", "市長", "院長",
    "冠軍", "最新", "今年", "去年", "2024", "2025", "2026",
)


def _is_external_fact_query(user_text: str) -> bool:
    t = (user_text or "").strip().lower()
    if not t or RE_LOCAL_HOST_QUERY.search(t) or any(k in t for k in _LOCAL_OR_CHAT_KEYWORDS):
        return False
    return any(k in t for k in _EXTERNAL_FACT_OVERRIDE_HINTS)


def _build_searxng_query(raw_query: str) -> str:
    """清理標點，並為含時間相對詞（現任/上一任/前任/最新等）且未指定年份的查詢補上今年年份"""
    q = (raw_query or "").strip(" ？?。！!，,\t\r\n")
    if not q:
        return ""
    if any(k in q for k in _TIME_RELATIVE_SEARCH_HINTS) and not re.search(r"20\d{2}", q):
        q = f"{q} {datetime.now().year}"
    return q


def _build_web_override_prompt(search_result: str) -> str:
    """注入今日日期與最高優先級事實覆寫指令，防止 3B 模型固守舊記憶"""
    today_str = datetime.now().strftime("%Y年%m月%d日")
    return (
        f"【系統即時事實覆寫｜今日日期：{today_str}】\n"
        f"以下是剛剛從網路即時搜尋到的最新資料，請務必以此為唯一事實依據回答問題。"
        f"請特別注意資料中的年份與任期先後順序（以今日 {today_str} 為基準判斷現任、上一任或最新狀態）。"
        f"若你的訓練記憶與以下資料衝突，一律以以下最新資料為準，嚴禁使用舊記憶反駁或補充過期資訊：\n"
        f"{search_result}"
    )


def _inject_web_results_into_user_msg(messages: list, user_text: str, search_result: str) -> list:
    """將今日日期與最新搜尋結果直接包進最後一則 user message，避免 qwen2.5:3b 忽略尾端 system message"""
    today_str = datetime.now().strftime("%Y年%m月%d日")
    wrapped_user = (
        f"【今日{today_str}最新網路資料】\n"
        f"{search_result}\n\n"
        f"請嚴格以上方最新資料與今日日期為唯一依據回答（與舊記憶衝突時以最新資料為準，注意現任與上一任區別），"
        f"用臺灣繁體中文口語精簡作答：\n問題：{user_text}"
    )
    enriched = list(messages)
    if enriched and enriched[-1].get("role") == "user":
        enriched[-1] = {"role": "user", "content": wrapped_user}
    else:
        enriched.append({"role": "user", "content": wrapped_user})
    return enriched


def _try_fast_searxng_enrich(messages: list, user_text: str):
    """偵測明確搜尋語句或一般事實疑問時，直接抓 SearXNG 並將結果包入最後一則 user message"""
    if not (OLLAMA_ENABLE_WEB_TOOLS and station_state.get("net_ok", True)):
        return messages, False
    if RE_LOCAL_HOST_QUERY.search(user_text or ""):
        return messages, False

    wt = globals().get("web_tools")
    forced_q = _extract_force_web_query(user_text)
    if forced_q and wt is not None:
        query = _build_searxng_query(forced_q)
        speak_async("好，我幫您上網查一下。", prebuilt_key="searching", bypass_lock=True)
        result = wt.search_web_searxng(query, limit=3)
        Log.sys(f"🌐 [強制聯網搜尋] SearXNG({query}) -> {str(result)[:80]}")
        return _inject_web_results_into_user_msg(messages, user_text, result), True
    if _should_auto_web_search(user_text) and wt is not None:
        query = _build_searxng_query(user_text)
        speak_async("好，我幫您查一下。", prebuilt_key="searching", bypass_lock=True)
        result = wt.search_web_searxng(query, limit=3)
        Log.sys(f"🌐 [通用自動聯網] SearXNG({query}) -> {str(result)[:80]}")
        return _inject_web_results_into_user_msg(messages, user_text, result), True
    if not (HAS_WEB_TOOLS and OLLAMA_FAST_SEARCH and wt is not None):
        return messages, False
    m = RE_FAST_SEARCH.search(user_text or "")
    if m:
        query = _build_searxng_query(m.group(1))
    elif RE_TRAFFIC_SEARCH.search(user_text or ""):
        query = f"{(user_text or '').strip('？?。，, ')} 即時路況"
    elif RE_WEATHER_SEARCH.search(user_text or ""):
        query = f"{(user_text or '').strip('？?。，, ')} 即時天氣"
    elif RE_FACT_SEARCH.search(user_text or ""):
        query = _build_searxng_query(user_text)
    else:
        return messages, False
    if not query:
        return messages, False

    speak_async("好，我幫您查一下。", prebuilt_key="searching", bypass_lock=True)
    result = wt.search_web_searxng(query, limit=3)
    Log.sys(f"⚡ [FastSearch] SearXNG({query}) -> {str(result)[:80]}")
    return _inject_web_results_into_user_msg(messages, user_text, result), True


def _resolve_web_tools_if_needed(messages: list, user_text: str) -> list:
    """僅在提問含聯網意圖時執行 Tool Calling 預檢，並把抓到的資料補進 messages"""
    if not (HAS_WEB_TOOLS and OLLAMA_ENABLE_WEB_TOOLS and station_state.get("net_ok", True)):
        return messages
    if not any(h in (user_text or "").lower() for h in WEB_TOOL_HINTS):
        return messages

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "tools": web_tools.WEB_TOOLS_SCHEMA,
        "stream": False,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": {
            "num_ctx": OLLAMA_NUM_CTX,
            "num_thread": OLLAMA_NUM_THREADS,
            "temperature": 0.2,
        },
    }
    try:
        r = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=(1.5, OLLAMA_READ_TIMEOUT))
        if not r.ok:
            return messages
        msg = r.json().get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            return messages

        enriched = list(messages)
        enriched.append(msg)
        for tc in tool_calls:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            handler = web_tools.TOOL_DISPATCH.get(name)
            result = handler(args) if handler else f"未知工具: {name}"
            Log.sys(f"🌍 [WebTool] {name}({args}) -> {str(result)[:80]}")
            enriched.append({"role": "tool", "name": name, "content": str(result)})
        return enriched
    except Exception as e:
        Log.file_warn(f"WebTool 預檢略過: {e}", throttle_key="webtool_err", min_interval=15.0)
        return messages


def ask_local_ollama(user_text: str) -> str:
    station_state["last_user_question"] = user_text
    is_force_web = bool(_extract_force_web_query(user_text))
    if HAS_MEMORY_ENGINE and not is_force_web:
        fixed = memory_engine.find_correction(user_text)
        if fixed:
            Log.ok("🎓 [糾錯學習命中] 直接回覆修正答案")
            return fixed
    if not is_force_web:
        cached_reply = _smart_cache_get(user_text)
        if cached_reply:
            return cached_reply
    if HAS_FAST_APIS and station_state.get("net_ok", True) and not is_force_web:
        fast_ans, fast_cat = fast_apis.try_fast_structured_answer(user_text)
        if fast_ans:
            _smart_cache_put(user_text, fast_ans)
            Log.ok(f"⚡ [極速結構化 API:{fast_cat}] 繞過 SearXNG 直接回覆")
            return fast_ans
    if station_state.get("cpu_temp", 0.0) >= OLLAMA_MAX_TEMP:
        Log.warn(f"[Ollama:SKIP] CPU 溫度過高 ({station_state['cpu_temp']:.1f}°C)")
        return f"劉老師，目前主機溫度達 {station_state['cpu_temp']:.1f} 度，為保護硬體暫停地端推理。"

    sys_instruct = _build_ollama_system_prompt()
    with ollama_history_lock:
        messages = [{"role": "system", "content": sys_instruct}] + list(ollama_history) + [{"role": "user", "content": user_text}]

    use_kb_only = not is_force_web and not _is_external_fact_query(user_text)
    mem_ctx = memory_engine.build_context_snippet(user_text, max_chars=180) if (HAS_MEMORY_ENGINE and use_kb_only) else ""
    fast_hit = False
    if mem_ctx:
        Log.ok(f"📚 [記憶/知識庫命中] {mem_ctx[:60]}")
        messages[-1] = {
            "role": "user",
            "content": f"請優先參考以下個人資料回答問題（口語精簡）：\n{mem_ctx}\n使用者問題：{user_text}",
        }
    else:
        messages, fast_hit = _try_fast_searxng_enrich(messages, user_text)
        if not fast_hit:
            messages = _resolve_web_tools_if_needed(messages, user_text)

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": {
            "num_ctx": OLLAMA_NUM_CTX,
            "num_thread": OLLAMA_NUM_THREADS,
            "num_predict": 95,
            "temperature": 0.2 if fast_hit else 0.4,
        },
    }

    read_timeout = max(OLLAMA_READ_TIMEOUT, 45.0) if fast_hit else OLLAMA_READ_TIMEOUT
    t0 = time.time()
    try:
        resp = requests.post(f"{OLLAMA_URL}/api/chat", json=payload, timeout=(1.5, read_timeout))
        if not resp.ok:
            station_state["ollama_ok"] = False
            Log.error(f"[Ollama:HTTP] {resp.status_code}: {resp.text[:200]}")
            return "抱歉劉老師，地端模型服務回應異常，請檢查 Ollama 狀態。"

        data = resp.json()
        raw = (data.get("message") or {}).get("content") or ""
        text = to_tw_zh(RE_THINK_BLOCK.sub("", raw))
        if not text:
            return "抱歉劉老師，地端模型沒有產生有效回覆。"

        station_state["ollama_ok"] = True
        load_s = data.get("load_duration", 0) / 1e9
        eval_s = data.get("eval_duration", 0) / 1e9
        cnt = data.get("eval_count", 0)
        tps = (cnt / eval_s) if eval_s > 0 else 0.0
        station_state["ollama_last_tps"] = tps

        reply_clean = text[:OLLAMA_MAX_REPLY_CHARS]
        with ollama_history_lock:
            ollama_history.append({"role": "user", "content": user_text})
            ollama_history.append({"role": "assistant", "content": reply_clean})

        _smart_cache_put(user_text, reply_clean)
        Log.ok(f"[Ollama] {OLLAMA_MODEL} | total={(time.time()-t0):.2f}s load={load_s:.2f}s {tps:.1f} tok/s")
        return reply_clean
    except requests.exceptions.Timeout:
        Log.warn(f"[Ollama:TIMEOUT] 超過 {read_timeout}s")
        return "抱歉劉老師，地端模型思考逾時，請簡化問題再試一次。"
    except Exception as e:
        station_state["ollama_ok"] = False
        Log.exc(f"[Ollama:ERR] {e}")
        return "抱歉劉老師，無法連線到本機 Ollama 服務，請確認服務是否啟動。"


def ask_local_ollama_stream(user_text: str):
    """V2.10 完整語意切句 + 雙執行緒零停頓管線（Synthesizer + Player）"""
    if station_state.get("cpu_temp", 0.0) >= OLLAMA_MAX_TEMP:
        Log.warn(f"[Ollama:SKIP] CPU 溫度過高 ({station_state['cpu_temp']:.1f}°C)")
        speak_async(f"劉老師，主機溫度達 {station_state['cpu_temp']:.1f} 度，為保護硬體暫停地端推理。")
        return

    sys_instruct = _build_ollama_system_prompt()
    with ollama_history_lock:
        messages = [{"role": "system", "content": sys_instruct}] + list(ollama_history) + [{"role": "user", "content": user_text}]

    messages, fast_hit = _try_fast_searxng_enrich(messages, user_text)
    if not fast_hit:
        messages = _resolve_web_tools_if_needed(messages, user_text)

    payload = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": True,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": {
            "num_ctx": OLLAMA_NUM_CTX,
            "num_thread": OLLAMA_NUM_THREADS,
            "num_predict": 95,
            "temperature": 0.2 if fast_hit else 0.4,
        },
    }

    sentence_q = queue.Queue()
    audio_q = queue.Queue(maxsize=4)
    emo = emotion_display.detect_emotion(user_text, "") if HAS_EMOTION_DISPLAY else None

    def _tts_synthesizer():
        try:
            while station_state["running"]:
                sent = sentence_q.get()
                if sent is None:
                    break
                clean = to_tw_zh(sent)
                if not clean:
                    continue
                bundle = synthesize_tts_to_memory(clean)
                if bundle is not None:
                    audio_q.put((clean, bundle))
        finally:
            audio_q.put(None)

    def _tts_player():
        while station_state["speaking"] and station_state["running"]:
            time.sleep(0.05)
        station_state["speaking"] = True
        status_led_blue.value = True
        set_screen_power(True)
        if emo:
            now_ts = time.time()
            station_state["emotion"] = emo
            station_state["emotion_start_ts"] = now_ts
            station_state["emotion_until"] = now_ts + _calc_emotion_hold_sec("")
            station_state["card_hold_until"] = 0.0
            station_state["mode"] = "EMOTION"
            Log.ai(f"🎭 [情緒表情] 串流命中 {emo}，顯示動態表情")
        else:
            station_state["emotion"] = None
            station_state["emotion_start_ts"] = 0.0
            station_state["emotion_until"] = 0.0
            station_state["mode"] = "RADAR"
        try:
            while station_state["running"]:
                item = audio_q.get()
                if item is None:
                    break
                clean, bundle = item
                Log.ai(f"🗣️ [串流播報] 「{clean}」")
                _play_bundle_blocking(bundle)
        finally:
            station_state["fft"].fill(0.0)
            if not emo:
                station_state["mode"] = "DASHBOARD"
            station_state["speaking"] = False
            try:
                status_led_blue.value = False
            except Exception:
                pass

    synth_t = threading.Thread(target=_tts_synthesizer, name="OllamaTTSSynth", daemon=True)
    play_t = threading.Thread(target=_tts_player, name="OllamaTTSPlay", daemon=True)
    synth_t.start()
    play_t.start()

    think_state = {"in_think": False, "carry": ""}
    buf, spoken_parts, total_chars, t0, first_sent = "", [], 0, time.time(), True

    read_timeout = max(OLLAMA_READ_TIMEOUT, 45.0) if fast_hit else OLLAMA_READ_TIMEOUT
    try:
        with requests.post(
            f"{OLLAMA_URL}/api/chat", json=payload, stream=True, timeout=(1.5, read_timeout)
        ) as resp:
            if not resp.ok:
                station_state["ollama_ok"] = False
                Log.error(f"[Ollama:STREAM_HTTP] {resp.status_code}: {resp.text[:200]}")
                sentence_q.put("抱歉劉老師，地端模型服務回應異常。")
                return

            for raw_line in resp.iter_lines(decode_unicode=True):
                if not station_state["running"] or not raw_line:
                    continue
                data = json.loads(raw_line)
                piece = _strip_think_stream((data.get("message") or {}).get("content") or "", think_state)
                if piece:
                    buf += piece

                while True:
                    m = RE_SENT_END.search(buf)
                    # 優先等完整句號/問號/驚嘆號；僅在長句時才於逗號切分，維持真人語調
                    comma_min = 18 if first_sent else 32
                    if not m and len(buf) >= comma_min:
                        m = RE_SENT_COMMA.search(buf)
                    if not m:
                        break
                    sent = to_tw_zh(buf[:m.end()])
                    buf = buf[m.end():]
                    if len(sent) < 6 and first_sent:
                        buf = sent + buf
                        break
                    remain = OLLAMA_MAX_REPLY_CHARS - total_chars
                    if remain <= 0:
                        data["done"] = True
                        break
                    sent = sent[:remain]
                    total_chars += len(sent)
                    if first_sent:
                        Log.ok(f"⚡ [TTFA 首句生成] {(time.time() - t0):.2f}s")
                        first_sent = False
                    spoken_parts.append(sent)
                    sentence_q.put(sent)

                if data.get("done"):
                    eval_s = data.get("eval_duration", 0) / 1e9
                    cnt = data.get("eval_count", 0)
                    if eval_s > 0:
                        station_state["ollama_last_tps"] = cnt / eval_s
                    break

        tail = to_tw_zh((buf + think_state["carry"]).replace("<think>", "").replace("</think>", ""))
        if tail and total_chars < OLLAMA_MAX_REPLY_CHARS:
            tail = tail[:OLLAMA_MAX_REPLY_CHARS - total_chars]
            spoken_parts.append(tail)
            sentence_q.put(tail)

        full_reply = "".join(spoken_parts).strip()
        if full_reply:
            if emo:
                station_state["emotion_until"] = max(
                    station_state.get("emotion_until", 0.0),
                    t0 + _calc_emotion_hold_sec(full_reply),
                )
            station_state["ollama_ok"] = True
            with ollama_history_lock:
                ollama_history.append({"role": "user", "content": user_text})
                ollama_history.append({"role": "assistant", "content": full_reply})
            Log.ok(f"[Ollama:STREAM] {OLLAMA_MODEL} | total={(time.time()-t0):.2f}s | {station_state['ollama_last_tps']:.1f} tok/s")
    except Exception as e:
        station_state["ollama_ok"] = False
        Log.exc(f"[Ollama:STREAM_ERR] {e}")
        if not spoken_parts:
            sentence_q.put("抱歉劉老師，地端模型串流回應異常，請稍後再試。")
    finally:
        sentence_q.put(None)
        synth_t.join(timeout=30.0)
        play_t.join(timeout=30.0)


# ================= 離線 STT（faster-whisper int8）與全功能語音控制 =================
if "audioop" not in sys.modules:
    import types as std_types
    sys.modules["audioop"] = sys.modules["pyaudioop"] = std_types.ModuleType("audioop")

try:
    import speech_recognition as sr
    HAS_SR, recognizer_sr = True, sr.Recognizer()
except Exception as e:
    HAS_SR, recognizer_sr = False, None
    Log.exc(f"speech_recognition 載入失敗: {e}")


def kws_daemon():
    """背景執行緒：即時監聽本地喚醒詞 (老法師 / 賈維斯)，命中立即喚醒免上傳雲端"""
    if not (HAS_SHERPA_VOICE and USE_SHERPA_KWS and sherpa_voice.init_kws()):
        return
    Log.ok("🎯 sherpa-onnx 本地喚醒詞引擎 (KWS) 已就緒")
    while station_state["running"]:
        try:
            chunk_16k = _kws_audio_q.get(timeout=0.5)
        except queue.Empty:
            continue
        if station_state["speaking"] or station_state["recognizing_wake"] or station_state.get("ai_busy"):
            continue
        if not is_voice_authorized() or station_state.get("waiting_command"):
            continue
        hit = sherpa_voice.feed_kws_16k(chunk_16k)
        if hit:
            if station_state["speaking"]:
                _tts_abort_event.set()
                try:
                    sd.stop()
                except Exception:
                    pass
                Log.ok(f"⚡ [語音打斷 Barge-in] 偵測到: 【{hit}】，立即中斷播報！")
            else:
                Log.ok(f"🎯 [本地 KWS 秒速喚醒] 偵測到: 【{hit}】")
            station_state["last_heard"] = f"「{hit}」"
            station_state["voice_cmd_chunks"].clear()
            station_state["voice_active_frames"] = station_state["voice_silence_frames"] = 0
            handle_voice_command(hit)


def _transcribe_offline_whisper(audio_float_48k: np.ndarray) -> str:
    global _whisper_model
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        Log.file_warn("未安裝 faster-whisper，無法執行離線 STT。", throttle_key="no_whisper", min_interval=60.0)
        return ""

    with _whisper_lock:
        if _whisper_model is None:
            Log.sys(f"🎙️ 首次載入離線 Whisper ({WHISPER_MODEL_NAME}, int8, threads=3)...")
            _whisper_model = WhisperModel(
                WHISPER_MODEL_NAME, device="cpu", compute_type="int8", cpu_threads=3
            )
        model = _whisper_model

    audio_16k = np.ascontiguousarray(audio_float_48k[::3], dtype=np.float32)
    segments, _ = model.transcribe(
        audio_16k,
        language="zh",
        beam_size=1,
        vad_filter=True,
        initial_prompt=WHISPER_INITIAL_PROMPT,
    )
    return to_tw_zh("".join(seg.text for seg in segments))


VOICE_DELETE_CONFIRM_SEC = 12.0
_VOICE_DELETE_TRIGGER_KEYWORDS = ("刪掉這首歌", "刪除這首歌", "刪掉這首", "不喜歡這首歌")
_VOICE_DELETE_CANCEL_KEYWORDS = ("取消", "不要", "算了", "留著")
_VOICE_DELETE_CONFIRM_KEYWORDS = ("確認刪除", "確定刪除", "確認", "確定", "是的")


def _clear_pending_voice_music_delete():
    station_state["pending_delete_music_path"] = ""
    station_state["pending_delete_music_until"] = 0.0


def _handle_voice_music_delete_flow(user_text: str) -> bool:
    """語音「刪掉這首歌」12 秒二次確認流程；攔截並處理時回傳 True。"""
    c = (user_text or "").strip()
    now_t = time.time()

    pending_path = station_state.get("pending_delete_music_path") or ""
    pending_until = float(station_state.get("pending_delete_music_until") or 0.0)

    # 超過 12 秒自動清除待確認狀態，不影響正常對話
    if pending_path and (pending_until <= 0.0 or now_t > pending_until):
        _clear_pending_voice_music_delete()
        pending_path = ""
        pending_until = 0.0

    if not c:
        return False

    # 1. 確認視窗內優先檢查取消（安全優先）與確認指令
    if pending_path:
        if any(k in c for k in _VOICE_DELETE_CANCEL_KEYWORDS):
            _clear_pending_voice_music_delete()
            Log.ok("🗑️ 語音二次確認：已取消刪除歌曲。")
            speak_async("已取消刪除歌曲。")
            return True

        if any(k in c for k in _VOICE_DELETE_CONFIRM_KEYWORDS):
            target_path = pending_path
            _clear_pending_voice_music_delete()
            status, result_msg = _delete_current_music_file(target_path)
            voice_msg = re.sub(
                r"[\U0001F300-\U0001FAFF\u2139\u23ED\u26A0\u26D4\uFE0F]+",
                "",
                result_msg or "",
            )
            voice_msg = re.sub(r"\s*\n+\s*", " ", voice_msg).strip()
            if not voice_msg:
                voice_msg = "已完成刪除歌曲。" if status == "OK" else "刪除歌曲未完成。"
            speak_async(voice_msg)
            return True

    # 2. 偵測刪歌觸發詞：檢查播放狀態並開啟 12 秒確認視窗（此時絕不刪檔）
    if any(k in c for k in _VOICE_DELETE_TRIGGER_KEYWORDS):
        cur = music_state.get("current_song")
        if not cur or not is_music_playing():
            _clear_pending_voice_music_delete()
            speak_async("目前沒有播放中的音樂，無法刪除。")
            return True

        title = os.path.splitext(os.path.basename(cur))[0].replace("_FAV", "").replace("_fav", "")
        station_state["pending_delete_music_path"] = cur
        station_state["pending_delete_music_until"] = now_t + VOICE_DELETE_CONFIRM_SEC
        Log.warn(f"🗑️ 語音請求刪歌，等待 {int(VOICE_DELETE_CONFIRM_SEC)} 秒二次確認: {os.path.basename(cur)}")
        speak_async(f"確定要永久刪除『{title}』嗎？請說確認刪除或取消。")
        return True

    return False


def _extract_clean_image_request(user_text: str) -> tuple[str, str]:
    """正規化找圖語句並呼叫 image_viewer.extract_image_request，清理殘留口語前綴與語氣詞"""
    raw = to_tw_zh((user_text or "").strip())
    if not raw:
        return "", ""

    trimmed = re.sub(r"[。，！？?!\s]+$", "", raw)
    trimmed = re.sub(r"(?:嗎|呢|吧|喔|哦|呀|啊)+$", "", trimmed).strip(" 。，！？?!")
    source_mode, query = image_viewer.extract_image_request(trimmed)
    if not source_mode or not query:
        return "", ""
    if query == "__LATEST__":
        return source_mode, "__LATEST__"

    cleaned = query
    if any(k in trimmed for k in ("找圖", "搜圖", "看圖")):
        cleaned = re.sub(r"^圖[\s：:，,]*", "", cleaned)

    for _ in range(3):
        prev = cleaned
        cleaned = re.sub(
            r"^(?:請|我想|我要|幫我|給我|可以|你可以)+",
            "",
            cleaned,
        ).strip(" ：:，,的")
        cleaned = re.sub(
            r"^(?:從)?(?:上網|網路|網上|本地|本機)(?:相簿|資料夾|硬碟)?",
            "",
            cleaned,
        ).strip(" ：:，,的")
        cleaned = re.sub(
            r"^(?:找一下|找一張|找張|找圖|搜圖|看圖|搜尋|搜索|查一下|查查看|查詢|顯示|看一下|看一張|看張|秀出|打開|開啟|從|找|搜|看)",
            "",
            cleaned,
        ).strip(" ：:，,的")
        cleaned = re.sub(
            r"^(?:一張)?(?:圖片|照片|相片|圖像)",
            "",
            cleaned,
        ).strip(" ：:，,的")
        cleaned = re.sub(r"^一張(?=.+)", "", cleaned).strip(" ：:，,的")
        if cleaned == prev:
            break

    cleaned = re.sub(r"(?:的)?(?:圖片|照片|相片|圖像|長什麼樣子|長怎樣)$", "", cleaned).strip(" ：:，,的")
    if source_mode == "local" and (not cleaned or cleaned in ("最新", "剛剛", "剛才", "剛傳", "最後", "這張", "全部")):
        return "local", "__LATEST__"
    return (source_mode, cleaned) if len(cleaned) >= 1 else ("", "")


def try_handle_image_request(user_text: str, tg_chat_id=None) -> bool:
    """解析語音或文字找圖需求；命中時呼叫新版 image_viewer.get_image_for_display() 並切換 ST7789 至 IMAGE_VIEW"""
    if not (HAS_IMAGE_VIEWER and image_viewer is not None):
        return False
    source_mode, query = _extract_clean_image_request(user_text)
    if not source_mode or not query:
        return False

    width = disp.width if isinstance(getattr(disp, "width", None), int) else 240
    height = disp.height if isinstance(getattr(disp, "height", None), int) else 320
    img, src_label = image_viewer.get_image_for_display(
        query, source_mode=source_mode, width=width, height=height
    )
    if img is not None:
        now_ts = time.time()
        station_state["last_seen_ts"] = now_ts
        if not station_state.get("screen_on", False) or not getattr(backlight, "value", True):
            set_screen_power(True)
            backlight.value = True
        station_state["image_frame"] = img
        station_state["image_until"] = now_ts + 18.0
        if query == "__LATEST__":
            station_state["image_caption"] = src_label or "最新本地照片"
            reply_msg = f"已從{src_label}顯示最新本地照片。" if src_label else "已在螢幕顯示最新本地照片。"
        else:
            station_state["image_caption"] = f"{query}（{src_label}）" if src_label else query
            reply_msg = f"已從{src_label}找到並顯示「{query}」的圖片。" if src_label else f"已在螢幕顯示「{query}」的圖片。"
        station_state["emotion"] = None
        station_state["emotion_start_ts"] = 0.0
        station_state["emotion_until"] = 0.0
        station_state["card_hold_until"] = 0.0
        station_state["mode"] = "IMAGE_VIEW"
        Log.ok(f"🖼️ [圖片顯示] 關鍵字={query} | 來源={src_label or source_mode} | 維持 18.0s")
        speak_async(reply_msg, preserve_display=True)
        if tg_chat_id:
            send_tg_message(tg_chat_id, f"🖼️ {reply_msg}", None)
        return True

    fail_msg = "抱歉，目前本地相簿中沒有任何照片。" if query == "__LATEST__" else f"抱歉，目前找不到「{query}」的圖片。"
    speak_async(fail_msg)
    if tg_chat_id:
        send_tg_message(tg_chat_id, f"⚠️ {fail_msg}", None)
    return True


def try_execute_voice_control(cmd: str) -> bool:
    """嘗試執行全套本地控制與高頻聯網直達指令；命中回傳 True"""
    c = (cmd or "").strip()
    c_low = c.lower()

    # 0. 語音刪歌 12 秒二次確認流程（掛載於最前端，確保確認視窗內優先攔截）
    if _handle_voice_music_delete_flow(c):
        return True

    if not c:
        return False

    # 1. 停止音訊 / 響鈴 / 停止播放音樂
    if any(k in c for k in ("停止音訊", "全部停止", "停止全部", "全部安靜", "安靜")):
        stop_all_audio_cmd()
        speak_async("響鈴與音樂已全面停止。")
        return True
    if any(k in c for k in ("停止播放", "停止音樂", "暫停播放", "暫停音樂", "關掉音樂", "停音樂", "音樂停")) or c == "停":
        if station_state.get("ringing_type"):
            station_state["ringing_type"] = None
            speak_async("響鈴已停止。")
        else:
            was_playing = stop_music_cmd()
            speak_async("音樂已停止。" if was_playing else "目前沒有播放中的音樂。")
        return True

    # 2. 現場畫面 / 拍照推播
    if any(k in c for k in ("現場畫面", "拍照", "拍張照", "傳送畫面", "傳照片", "看現場")):
        _, msg = capture_and_push_snapshot()
        speak_async(msg)
        return True

    # 3. 螢幕喚醒 / 休眠
    if any(k in c for k in ("螢幕喚醒", "喚醒螢幕", "打開螢幕", "開啟螢幕", "亮螢幕")):
        station_state["last_seen_ts"] = time.time()
        set_screen_power(True)
        station_state["mode"] = "DASHBOARD"
        speak_async("螢幕已喚醒，切換至儀表板模式。")
        return True
    if any(k in c for k in ("關閉螢幕", "關螢幕", "螢幕休眠", "關掉螢幕")):
        speak_async("好的，即將關閉螢幕。")
        threading.Timer(2.5, lambda: set_screen_power(False)).start()
        return True

    # 3.5 本地／網路圖片搜尋與 ST7789 顯示（於一般聊天與網路 ping 檢查前優先攔截）
    if try_handle_image_request(c):
        return True

    # 4. 系統狀態 / 環境 / 時間 / 網路 / 空品
    if any(k in c for k in ("系統狀態", "查看狀態", "簡報系統", "環境簡報", "目前狀態")):
        speak_async(build_system_status_report(for_voice=True))
        return True
    if any(k in c for k in ("幾點", "現在時間")) and len(c) <= 12:
        speak_async(f"現在時間是 {datetime.now().strftime('%H點%M分')}。")
        return True
    if any(k in c for k in ("幾月幾日", "幾月幾號", "今天幾號", "今天日期", "星期幾", "禮拜幾")) and len(c) <= 14:
        _wd = ("一", "二", "三", "四", "五", "六", "日")[datetime.now().weekday()]
        speak_async(f"今天是 {datetime.now().strftime('%Y年%m月%d日')}，星期{_wd}。")
        return True
    if ("網路" in c or "ping" in c_low) and len(c) <= 14:
        speak_async(f"網路 Ping 值為 {station_state['ping_ms']} 毫秒。")
        return True
    if any(k in c for k in ("天氣", "氣溫", "會不會下雨", "降雨機率")) and len(c) <= 14:
        _rem = re.sub(r"(台北|臺北|內湖|這裡|這邊|本地|目前|現在|今天|今日|天氣|狀況|如何|怎樣|怎麼樣|氣溫|溫度|幾度|會不會|下雨|降雨|機率|好不好|冷不冷|熱不熱|嗎|呢|啊|的|[？?\s])", "", c)
        if not _rem:
            aqi_part = f"，空氣品質{station_state['aqi_status']}" if station_state["aqi"] != "--" else ""
            speak_async(
                f"台北內湖目前{station_state['weather_desc']}，氣溫 {station_state['temp']} 度，"
                f"濕度 {station_state['hum']}%，降雨機率 {station_state['pop']}%{aqi_part}。"
            )
            return True
    if any(k in c_low for k in ("空氣品質", "空品", "aqi", "pm2.5")) and len(c) <= 14:
        if station_state["aqi"] != "--":
            speak_async(
                f"目前{station_state['aqi_station']}測站 AQI 為 {station_state['aqi']}，"
                f"狀態{station_state['aqi_status']}，細懸浮微粒 PM2.5 約 {station_state['pm25']}。"
            )
        else:
            speak_async(
                f"尚未取得環境部空品資料，目前內湖{station_state['weather_desc']}，"
                f"氣溫 {station_state['temp']} 度，濕度 {station_state['hum']}%，降雨機率 {station_state['pop']}%。"
            )
        return True

    # 4.5 財經股價與即時新聞快捷（0 LLM 延遲直達）
    if HAS_WEB_TOOLS and OLLAMA_ENABLE_WEB_TOOLS and station_state.get("net_ok", True):
        if any(k in c for k in ("股價", "大盤", "加權指數")) and len(c) <= 14:
            speak_async(to_tw_zh(web_tools.quick_stock_voice_query(c)))
            return True
        if "新聞" in c and len(c) <= 12:
            cat = "tech" if "科技" in c else "intworld" if "國際" in c else "finance" if "財經" in c else "general"
            speak_async(to_tw_zh(web_tools.get_taiwan_news(category=cat, limit=3)))
            return True

    # 5. 音樂面板全功能（上一首 / 下一首 / 音量 / 最愛 / 曲名 / 播放）
    if any(k in c for k in ("上一首", "前一首", "回上一首")):
        ok, msg = prev_music_cmd()
        if not ok:
            speak_async(msg)
        return True
    if any(k in c for k in ("下一首", "換一首", "切歌", "跳過這首")):
        ok, msg = next_music_cmd()
        if not ok:
            speak_async(msg)
        return True
    if "音量" in c:
        m_vol = RE_VOL_NUM.search(c)
        if m_vol and any(k in c for k in ("設", "調到", "改為", "變成", "為")):
            speak_async(adjust_volume_cmd(target=float(m_vol.group(1))))
            return True
    if any(k in c for k in ("大聲", "音量加", "增加音量", "調高音量", "音量調大", "聲音大")):
        speak_async(adjust_volume_cmd(delta=0.25))
        return True
    if any(k in c for k in ("小聲", "音量減", "降低音量", "調低音量", "音量調小", "聲音小")):
        speak_async(adjust_volume_cmd(delta=-0.25))
        return True
    if any(k in c for k in ("加入最愛", "這首喜歡", "收藏這首", "設為最愛")):
        status, _ = mark_current_song_favorite()
        if status == "OK":
            play_tone(2000, 0.1)
            speak_async("已將這首歌標記為最愛，未來將享有六成優先播放權。")
        elif status == "ALREADY":
            speak_async("這首歌已經在您的最愛清單中囉。")
        elif status == "ERROR":
            speak_async("加入最愛失敗，請檢查目錄權限。")
        else:
            speak_async("目前沒有播放中的音樂。")
        return True
    if any(k in c for k in ("現在播什麼", "這首歌叫什麼", "什麼歌")):
        cur = music_state.get("current_song")
        if cur and is_music_playing():
            title = os.path.splitext(os.path.basename(cur))[0].replace("_FAV", "").replace("_fav", "")
            speak_async(f"目前正在播放的是：{title}。")
        else:
            speak_async("目前沒有播放中的音樂。")
        return True
    if any(k in c for k in ("播放音樂", "放音樂", "聽音樂", "音樂面板", "開始播放")):
        _, msg = play_music_cmd()
        speak_async(msg)
        return True

    # 6. 計時面板全功能
    if any(k in c for k in ("取消計時", "刪除計時", "清除計時")):
        station_state["timers"].clear()
        if station_state.get("ringing_type") == "TIMER":
            station_state["ringing_type"] = None
        speak_async("已取消所有計時器。")
        return True
    if any(k in c for k in ("查看計時", "計時剩多久", "還有幾分鐘", "計時面板")):
        now_t = time.time()
        rem = [max(0, int(t["end_time"] - now_t)) for t in station_state["timers"] if t["active"]]
        if rem:
            speak_async(f"目前有 {len(rem)} 個計時器，最近一個剩餘 {min(rem)} 秒。")
        else:
            speak_async("目前沒有運作中的計時器，您可以直接說計時五分鐘。")
        return True
    if "計時" in c or "倒數" in c or RE_TIMER_SHORT.search(c):
        match = RE_TIMER_EXPR.search(c)
        if match:
            val = c2n(match.group(1))
            unit = match.group(2)
            sec = val * 3600 if "小時" in unit else val * 60 if "分" in unit else val
            station_state["timers"].append({"end_time": time.time() + sec, "active": True})
            speak_async(f"已設定 {val} {unit}的計時器。")
        else:
            speak_async("請告訴我具體時間，例如：計時五分鐘。")
        return True

    # 7. 鬧鐘面板全功能（同時支援 07:30 冒號格式與中文時間）
    if any(k in c for k in ("取消鬧鐘", "刪除鬧鐘", "清除鬧鐘")):
        station_state["alarms"].clear()
        if station_state.get("ringing_type") == "ALARM":
            station_state["ringing_type"] = None
        speak_async("已取消所有鬧鐘。")
        return True
    if any(k in c for k in ("查看鬧鐘", "有什麼鬧鐘", "幾點鬧鐘", "鬧鐘面板")):
        act = [a["time"] for a in station_state["alarms"] if a["active"]]
        if act:
            speak_async(f"目前已設定的鬧鐘有：{'、'.join(act)}。")
        else:
            speak_async("目前沒有設定鬧鐘，您可以說設早上七點半鬧鐘。")
        return True
    if "鬧鐘" in c:
        m_colon = RE_ALARM_COLON.search(c)
        if m_colon:
            h, m = int(m_colon.group(1)), int(m_colon.group(2))
            if 0 <= h <= 23 and 0 <= m <= 59:
                station_state["alarms"].append({"time": f"{h:02d}:{m:02d}", "active": True, "triggered_today": False})
                speak_async(f"已設定 {h:02d} 點 {m:02d} 分的鬧鐘。")
                return True
        match = RE_ALARM_ZH.search(c)
        if match:
            ampm, h_str, m_str = match.groups()
            h = c2n(h_str)
            m = c2n(m_str) if m_str else 0
            if ampm in ["下午", "晚上"] and h < 12:
                h += 12
            elif ampm in ["早上", "上午"] and h == 12:
                h = 0
            station_state["alarms"].append({"time": f"{h:02d}:{m:02d}", "active": True, "triggered_today": False})
            speak_async(f"已設定{ampm if ampm else ''}{h_str}點{m_str if m_str else '整'}的鬧鐘。")
        else:
            speak_async("請告訴我具體時間，例如：早上七點半鬧鐘。")
        return True

    # 8. AGY 助理狀態與中止
    if any(k in c_low for k in ("agy狀態", "助理狀態", "agy 狀態")):
        with agy_lock:
            running = agy_state["running"]
            elapsed = int(time.time() - agy_state["start_ts"]) if running else 0
        speak_async(f"AGY 助理目前任務執行中，已進行 {elapsed} 秒。" if running else "AGY 助理目前待命中。")
        return True
    if any(k in c_low for k in ("中止任務", "停止agy", "停止 agy")):
        stopped = stop_agy_task()
        speak_async("已中止執行中的 AGY 任務。" if stopped else "目前沒有執行中的 AGY 任務。")
        return True

    # 9. 清除地端 AI 記憶
    if any(k in c for k in ("清除記憶", "忘記剛才", "重新對話", "清空對話")):
        with ollama_history_lock:
            ollama_history.clear()
        with smart_cache_lock:
            smart_answer_cache.clear()
        speak_async("已清除先前的對話記憶。")
        return True

    # 10. 長期個人記憶 / 語音糾錯 / 個人知識庫重建
    if HAS_MEMORY_ENGINE:
        m_mem = re.match(r"^(?:幫我)?(?:記住|記一下|記錄一下)[：:\s]*(.+)", c)
        if m_mem:
            fact = m_mem.group(1).strip("。，, ")
            if fact and memory_engine.add_memory(fact):
                speak_async(f"好的，我已經記住了：{fact}。")
                return True
        m_cor = re.match(r"^(?:答錯了|不對|錯了|修正)[，,、\s]*(?:正確(?:答案)?是|應該是)?[：:\s]*(.+)", c)
        if m_cor:
            ans = m_cor.group(1).strip("。，, ")
            last_q = station_state.get("last_user_question", "")
            if ans and last_q and memory_engine.add_correction(last_q, ans):
                with smart_cache_lock:
                    smart_answer_cache.clear()
                speak_async(f"了解，我已經修正了，下次會回答：{ans}。", user_text=c)
                return True
        if any(k in c for k in ("更新知識庫", "重新整理知識庫", "重載知識庫")):
            f_cnt, c_cnt = memory_engine.reindex_knowledge()
            speak_async(f"知識庫已更新完成，共載入 {f_cnt} 個檔案、{c_cnt} 個段落。")
            return True

    return False


def _dispatch_ollama_cmd(cmd: str):
    if station_state.get("ai_busy"):
        Log.warn("🤖 地端模型思考中，略過重複觸發")
        return
    station_state["ai_busy"] = True
    station_state["recognizing_wake"] = True
    play_tone(2400, 0.08)

    def _worker():
        Log.ai(f"🧠 [地端 Ollama] 思考中: 「{cmd}」")
        station_state["mic_status"] = "🤖思考中"
        status_led_blue.value = True

        try:
            if OLLAMA_SEAMLESS_SPEAK:
                reply_text = ask_local_ollama(cmd)
                while station_state["speaking"] and station_state["running"]:
                    time.sleep(0.05)
                speak_async(reply_text, user_text=cmd)
            elif OLLAMA_STREAM_SPEAK:
                ask_local_ollama_stream(cmd)
            else:
                done_evt = threading.Event()
                start_t = time.time()

                def _thinking_hint():
                    if not done_evt.wait(1.8):
                        speak_async("思考中...", prebuilt_key="thinking", bypass_lock=True)

                threading.Thread(target=_thinking_hint, name="ThinkingHint", daemon=True).start()
                reply_text = ask_local_ollama(cmd)
                done_evt.set()
                while station_state["speaking"] and station_state["running"]:
                    time.sleep(0.05)
                if time.time() - start_t >= 2.5 and reply_text:
                    play_tone(1500, 0.05)
                    time.sleep(0.15)
                speak_async(reply_text, user_text=cmd)
        except Exception as e:
            Log.exc(f"_dispatch_ollama_cmd 異常: {e}")
        finally:
            station_state["ai_busy"] = False
            station_state["recognizing_wake"] = False
            if not station_state["speaking"]:
                station_state["mic_status"] = "待命" if is_voice_authorized() else "需鎖定"
                try:
                    status_led_blue.value = False
                except Exception:
                    pass

    threading.Thread(target=_worker, name="OllamaDispatch", daemon=True).start()


def handle_voice_command(recognized_text: str):
    t = recognized_text.strip()
    t_low = t.lower()
    station_state["last_seen_ts"] = time.time()
    set_screen_power(True)

    if t == "我剛入座":
        play_tone(1800, 0.06)
        if HAS_EMOTION_DISPLAY:
            now_ts = time.time()
            station_state["emotion"] = "WELCOME"
            station_state["emotion_start_ts"] = now_ts
            station_state["emotion_until"] = now_ts + 4.5
            station_state["card_hold_until"] = 0.0
            station_state["mode"] = "EMOTION"
            Log.ai("🎭 [情緒表情] 人臉辨識喚醒，播放 WELCOME 動態喚醒動畫 (4.5s)")
            speak_async("歡迎回來，系統已就緒。", preserve_display=True)
        else:
            station_state["mode"] = "DASHBOARD"
            station_state["emotion"] = None
            station_state["emotion_start_ts"] = 0.0
            station_state["emotion_until"] = 0.0
            speak_async("歡迎回來，系統已就緒。")
        return

    station_state["mode"] = "DASHBOARD"
    station_state["emotion"] = None
    station_state["emotion_start_ts"] = 0.0
    station_state["emotion_until"] = 0.0
    station_state["image_frame"] = None
    station_state["image_until"] = 0.0
    station_state["image_caption"] = ""

    if t == "簡報系統與環境":
        play_tone(1800, 0.06)
        speak_async(build_system_status_report(for_voice=True))
        return
    if t == "一小時休息":
        play_tone(1800, 0.06)
        speak_async("劉老師，您連續工作一小時了，請起身活動一下喔。")
        return

    if station_state.get("waiting_command"):
        station_state["waiting_command"] = False
        if not t:
            speak_async("未聽清楚指令，請重新喚醒。")
            return
        if not try_execute_voice_control(t):
            _dispatch_ollama_cmd(t)
        return

    cmd_org = t
    matched_wake = False
    for w in WAKE_WORDS:
        if w in t_low:
            matched_wake = True
            cmd_org = t[t_low.find(w) + len(w):].strip(",.!?，。！？ ")
            break

    if matched_wake:
        play_tone(1800, 0.06)
        if not cmd_org:
            station_state["waiting_command"] = True
            station_state["command_ts"] = time.time()
            speak_async("我在，請說出指令或問題。", prebuilt_key="prompt")
            return
        if not try_execute_voice_control(cmd_org):
            _dispatch_ollama_cmd(cmd_org)
    else:
        if not try_execute_voice_control(t):
            _dispatch_ollama_cmd(t)


def verify_voice_async(audio_float_48k, is_manual_test=False):
    if station_state["recognizing_wake"] or station_state.get("ai_busy"):
        return
    if not is_manual_test and not is_voice_authorized():
        return
    station_state["recognizing_wake"] = True
    station_state["mic_status"] = "🔄解析中"
    status_led_blue.value = True

    def _check():
        proc = None
        dispatched = False
        try:
            pad = np.zeros(int(48000 * 0.20), dtype=np.float32)
            padded = np.concatenate([pad, audio_float_48k.astype(np.float32), pad])

            # 99 百分位數正規化，避免單點爆音壓低整段人聲
            p99 = float(np.percentile(np.abs(padded), 99.0))
            if p99 > 1e-5:
                padded = np.clip((padded / p99) * 0.80, -1.0, 1.0)

            text = ""
            google_failed = False

            if STT_ENGINE in ("sherpa", "offline") and HAS_SHERPA_VOICE:
                text = to_tw_zh(sherpa_voice.transcribe_sensevoice(padded))
            elif STT_ENGINE != "offline" and station_state.get("net_ok", True) and HAS_SR:
                proc = subprocess.Popen(
                    ['ffmpeg', '-f', 'f32le', '-ar', '48000', '-ac', '1', '-i', 'pipe:0',
                     '-af', 'highpass=f=120,lowpass=f=4500', '-f', 'flac', '-ar', '16000', '-ac', '1', 'pipe:1'],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
                )
                flac_bytes, _ = proc.communicate(input=padded.tobytes(), timeout=8)
                if flac_bytes:
                    dummy = sr.AudioData(b"\x00\x00", 16000, 2)
                    dummy.get_flac_data = lambda convert_rate=None, convert_width=None: flac_bytes
                    try:
                        text = recognizer_sr.recognize_google(dummy, language="zh-TW")
                    except sr.UnknownValueError:
                        text = ""
                    except sr.RequestError as e:
                        google_failed = True
                        Log.file_warn(f"Google STT 連線失敗，改由離線 Whisper 接手: {e}", throttle_key="stt_req", min_interval=15.0)
                    except Exception as e:
                        google_failed = True
                        Log.exc(f"Google STT 未知異常: {e}", throttle_key="stt_exc", min_interval=15.0)
            elif STT_ENGINE == "auto" and not station_state.get("net_ok", True):
                google_failed = True

            if STT_ENGINE == "offline" or (STT_ENGINE == "auto" and google_failed):
                text = to_tw_zh(sherpa_voice.transcribe_sensevoice(padded)) if HAS_SHERPA_VOICE else _transcribe_offline_whisper(padded)

            if text and len(text.strip()) > 0:
                clean_txt = text.strip()
                t_low = clean_txt.lower()
                station_state["last_heard_time"] = datetime.now().strftime("%H:%M")
                station_state["last_heard"] = f"「{clean_txt}」"

                is_triggered = (
                    station_state.get("waiting_command")
                    or any(w in t_low for w in WAKE_WORDS)
                    or is_manual_test
                )
                if is_triggered:
                    Log.ai(f"🎙️ 聽寫: 【{clean_txt}】")
                    handle_voice_command(clean_txt)
                    dispatched = station_state.get("ai_busy", False)
                elif station_state.get("pending_delete_music_path"):
                    if _handle_voice_music_delete_flow(clean_txt):
                        Log.ai(f"🎙️ 刪歌二次確認: 【{clean_txt}】")
        except Exception as e:
            Log.exc(f"verify_voice_async 異常: {e}", throttle_key="verify_voice", min_interval=10.0)
        finally:
            if proc:
                try:
                    proc.kill()
                    proc.wait(timeout=1)
                except Exception:
                    pass
            if not dispatched:
                station_state["recognizing_wake"] = False
                if not station_state["speaking"]:
                    station_state["mic_status"] = "等待指令" if station_state.get("waiting_command") else ("待命" if is_voice_authorized() else "需鎖定")
                    try:
                        status_led_blue.value = status_led_red.value = False
                    except Exception:
                        pass

    threading.Thread(target=_check, name="VoiceVerify", daemon=True).start()


def audio_in_callback(indata, frames, time_info, status):
    if status:
        Log.file_warn(f"麥克風輸入狀態警示: {status}", throttle_key="audio_in_status", min_interval=10.0)
    if station_state["speaking"]:
        station_state["mic_level"] = 0.0
        station_state["mic_bars"].fill(0.0)
        station_state["voice_cmd_chunks"].clear()
        station_state["voice_active_frames"] = 0
        return
    try:
        mono = indata[:, 0].astype(np.float32)
        mono -= np.mean(mono)
        rms = float(np.sqrt(np.mean(mono * mono)))
        raw_pct = min(100.0, (rms / 0.0035) * 100.0)
        station_state["mic_level"] = station_state["mic_level"] * 0.35 + raw_pct * 0.65

        if station_state["screen_on"] and len(mono) >= 256:
            w = PRECOMP_HANNING_2048 if len(mono) == 2048 else np.hanning(len(mono)).astype(np.float32)
            fft_r = np.abs(np.fft.rfft(mono * w))[2:194]
            if len(fft_r) == 192:
                b64 = fft_r.reshape(64, 3).mean(axis=1)
                station_state["max_fft_profile"] = np.maximum(station_state["max_fft_profile"] * 0.992, b64)
                ratio64 = b64 / np.maximum(station_state["max_fft_profile"], 1e-5)
                bar_target = np.clip(
                    ratio64.reshape(16, 4).mean(axis=1) * (station_state["mic_level"] * 0.35),
                    1.0 if raw_pct > 2 else 0.0, 24.0
                )
                station_state["mic_bars"] = station_state["mic_bars"] * 0.4 + bar_target * 0.6
                if station_state["mode"] == "RADAR":
                    station_state["fft"] = station_state["fft"] * 0.6 + (ratio64 * 100.0) * 0.4

        if station_state["force_record_frames"] > 0:
            station_state["voice_cmd_chunks"].append(mono.copy())
            station_state["force_record_frames"] -= 1
            station_state["mic_status"] = f"強制({station_state['force_record_frames']})"
            if station_state["force_record_frames"] == 0:
                verify_voice_async(np.concatenate(station_state["voice_cmd_chunks"]), True)
                station_state["voice_cmd_chunks"].clear()
            return

        if not is_voice_authorized():
            station_state["voice_cmd_chunks"].clear()
            station_state["voice_active_frames"] = station_state["voice_silence_frames"] = 0
            station_state["mic_status"] = "需鎖定"
            return

        if HAS_SHERPA_VOICE and USE_SHERPA_KWS and not station_state.get("waiting_command"):
            try:
                _kws_audio_q.put_nowait(mono[::3].copy())
            except queue.Full:
                pass

        if not station_state["recognizing_wake"] and not station_state.get("ai_busy"):
            is_speech = (raw_pct >= station_state["mic_trigger_thresh"]) and _is_webrtc_speech(mono)
            if is_speech:
                if station_state["voice_active_frames"] == 0:
                    station_state["voice_cmd_chunks"].extend(list(station_state["voice_pre_roll"]))
                station_state["voice_cmd_chunks"].append(mono.copy())
                station_state["voice_active_frames"] += 1
                station_state["voice_silence_frames"] = 0
                station_state["mic_status"] = "收音中"
                if len(station_state["voice_cmd_chunks"]) > VOICE_MAX_CHUNKS:
                    verify_voice_async(np.concatenate(station_state["voice_cmd_chunks"]), False)
                    station_state["voice_cmd_chunks"].clear()
                    station_state["voice_active_frames"] = 0
            else:
                station_state["voice_pre_roll"].append(mono.copy())
                if station_state["voice_active_frames"] > 0:
                    station_state["voice_silence_frames"] += 1
                    station_state["voice_cmd_chunks"].append(mono.copy())
                    if station_state["voice_silence_frames"] >= VOICE_SILENCE_FRAMES:
                        if station_state["voice_active_frames"] >= 4:
                            verify_voice_async(np.concatenate(station_state["voice_cmd_chunks"]), False)
                        else:
                            station_state["mic_status"] = "等待指令" if station_state.get("waiting_command") else "待命"
                        station_state["voice_cmd_chunks"].clear()
                        station_state["voice_active_frames"] = station_state["voice_silence_frames"] = 0
                else:
                    station_state["mic_status"] = "等待指令" if station_state.get("waiting_command") else "待命"
    except Exception as e:
        Log.exc(f"audio_in_callback 異常: {e}", throttle_key="audio_in_exc", min_interval=5.0, console=False)


def render_tft_screen(disp, fonts, cam_preview=None):
    if not station_state["screen_on"]:
        return

    mode = station_state["mode"]
    if mode == "IMAGE_VIEW":
        if (
            not station_state["speaking"]
            and station_state.get("image_until", 0.0) > 0.0
            and time.time() >= station_state["image_until"]
        ):
            station_state["image_frame"] = None
            station_state["image_until"] = 0.0
            station_state["image_caption"] = ""
            station_state["mode"] = "DASHBOARD"
            mode = "DASHBOARD"
        elif station_state.get("image_frame") is not None:
            backlight.value = True
            try:
                disp.image(station_state["image_frame"])
            except Exception as e:
                Log.exc(f"TFT 螢幕 SPI 更新異常: {e}", throttle_key="tft_spi", min_interval=10.0)
            time.sleep(0.25)
            return
        else:
            station_state["image_frame"] = None
            station_state["image_until"] = 0.0
            station_state["image_caption"] = ""
            station_state["mode"] = "DASHBOARD"
            mode = "DASHBOARD"

    if mode == "EMOTION":
        if (
            not station_state["speaking"]
            and station_state.get("emotion_until", 0.0) > 0.0
            and time.time() >= station_state["emotion_until"]
        ):
            station_state["emotion"] = None
            station_state["emotion_start_ts"] = 0.0
            station_state["emotion_until"] = 0.0
            station_state["mode"] = "DASHBOARD"
            mode = "DASHBOARD"
        elif HAS_EMOTION_DISPLAY and station_state.get("emotion"):
            width = disp.width if isinstance(getattr(disp, "width", None), int) else 240
            height = disp.height if isinstance(getattr(disp, "height", None), int) else 320
            emo = station_state["emotion"]
            now_ts = time.time()
            phase = (
                now_ts - station_state.get("emotion_start_ts", now_ts)
                if emo == "WELCOME"
                else now_ts
            )
            img = emotion_display.render_emotion_frame(
                emo, width, height, phase=phase
            )
            backlight.value = True
            try:
                disp.image(img)
            except Exception as e:
                Log.exc(f"TFT 螢幕 SPI 更新異常: {e}", throttle_key="tft_spi", min_interval=10.0)
            return
        else:
            station_state["emotion"] = None
            station_state["emotion_start_ts"] = 0.0
            station_state["emotion_until"] = 0.0
            station_state["mode"] = "DASHBOARD"
            mode = "DASHBOARD"

    font_xl, font_md, font_sm = fonts
    img = Image.new("RGB", (240, 320), (8, 12, 22))
    draw = ImageDraw.Draw(img)

    if not station_state["ollama_ok"]:
        llm_icon, llm_color = "×", (255, 60, 60)
    elif station_state["cpu_temp"] >= OLLAMA_MAX_TEMP:
        llm_icon, llm_color = "●", (255, 165, 0)
    else:
        llm_icon, llm_color = "●", (80, 255, 120)
    short_model = OLLAMA_MODEL.split(":")[0][:8]
    llm_str = f"LLM {llm_icon} {short_model}"

    if mode == "RADAR":
        cx, cy, base_r = 120, 165, 30
        draw.rectangle((0, 0, 240, 32), fill=(0, 45, 70))
        draw.text((8, 6), "[LOCAL] 老法師 語音核心", font=font_md, fill=(0, 255, 255))
        draw.ellipse((cx-base_r, cy-base_r, cx+base_r, cy+base_r), outline=(0, 120, 120), width=2)
        draw.ellipse((cx-70, cy-70, cx+70, cy+70), outline=(25, 40, 65), width=1)
        fft_arr = station_state["fft"]
        for i, (cos_a, sin_a, col) in enumerate(RADAR_LUT):
            amp = min(108.0, max(0.0, float(fft_arr[i])))
            x1, y1 = cx + base_r * cos_a, cy + base_r * sin_a
            x2, y2 = cx + (base_r + amp) * cos_a, cy + (base_r + amp) * sin_a
            draw.line((x1, y1, x2, y2), fill=col, width=3)
            if amp > 5.0:
                draw.ellipse((x2-1, y2-1, x2+1, y2+1), fill=(255, 255, 255))
        draw.text((12, 295), f"音量: {_fmt_vol(station_state['volume'])} | 聽辨: {station_state['last_heard'][:10]}", font=font_sm, fill=(150, 220, 255))

    elif mode == "INFO_CARD":
        theme = station_state.get("card_theme", "AI")
        title_def, hdr_bg, accent, card_bg = INFO_CARD_THEMES.get(theme, INFO_CARD_THEMES["AI"])
        title = station_state.get("card_title") or title_def

        # 頂部主題標題列與向量圖示
        draw.rectangle((0, 0, 240, 38), fill=hdr_bg)
        _draw_card_icon(draw, theme, 8, 7, accent)
        draw.text((38, 10), title, font=font_md, fill=(255, 255, 255))

        # 主文字卡片（圓角邊框 + 自動換行）
        try:
            draw.rounded_rectangle((8, 46, 232, 246), radius=10, fill=card_bg, outline=accent, width=2)
        except Exception:
            draw.rectangle((8, 46, 232, 246), fill=card_bg, outline=accent, width=2)

        lines = _wrap_text_for_tft(station_state.get("card_text", ""), font_md, max_width=204, max_lines=9)
        y_pos = 56
        for ln in lines:
            draw.text((18, y_pos), ln, font=font_md, fill=(242, 248, 255))
            y_pos += 20

        # 底部動態區：播報中顯示 24 條即時聲波；停留中顯示自動返回倒數進度條
        draw.rectangle((8, 254, 232, 290), fill=(12, 18, 30), outline=(40, 65, 95), width=1)
        if station_state["speaking"]:
            fft_arr = station_state["fft"]
            for i in range(24):
                amp = float(fft_arr[(i * 2) % 64])
                bh = int(min(26, max(2, amp * 0.28)))
                bx = 14 + i * 9
                draw.rectangle((bx, 285 - bh, bx + 6, 285), fill=accent)
            footer_txt = "🎙️ 語音播報中... | [C]返回"
        else:
            rem = max(0.0, station_state.get("card_hold_until", 0.0) - time.time())
            total = max(0.5, station_state.get("card_hold_total", 4.0))
            ratio = min(1.0, rem / total)
            draw.text((16, 259), f"即將返回主頁 ({rem:.1f}s)", font=font_sm, fill=accent)
            draw.rectangle((16, 278, 224, 284), fill=(30, 42, 60))
            bar_w = int(208 * ratio)
            if bar_w > 0:
                draw.rectangle((16, 278, 16 + bar_w, 284), fill=accent)
            footer_txt = f"{datetime.now().strftime('%H:%M:%S')} | [C]立即返回主頁"

        draw.rectangle((0, 296, 240, 320), fill=(18, 22, 34))
        draw.text((10, 301), footer_txt, font=font_sm, fill=(175, 195, 220))

    elif mode == "SPIDER":
        t = time.time()
        cx, cy = 120, 160
        draw.rectangle((0, 0, 240, 320), fill=(5, 0, 0))
        for i in range(1, 6):
            draw.rectangle((cx - i*25, cy - i*25, cx + i*25, cy + i*25), outline=(20, 10, 10), width=1)
        pulse = (t * 1.5) % 1.0
        pulse_r = int(120 * pulse)
        draw.ellipse((cx-pulse_r, cy-pulse_r, cx+pulse_r, cy+pulse_r), outline=(int(255*(1-pulse)), 0, 0), width=1)
        core_r = 10 + 4 * math.exp(-((t*2) % 1)*5)
        draw.polygon([(cx, cy-core_r-5), (cx+core_r+5, cy), (cx, cy+core_r+5), (cx-core_r-5, cy)], fill=(150, 0, 0), outline=(255, 50, 50))
        for j in range(8):
            twitch = math.sin(t * 8 + j * 5.3) ** 7
            base_angle = math.radians(j * 45)
            jx = cx + (35 + 15 * abs(twitch)) * math.cos(base_angle)
            jy = cy + (35 + 15 * abs(twitch)) * math.sin(base_angle)
            draw.line((cx, cy, jx, jy), fill=(80, 100, 120), width=3)
            j2_angle = base_angle + (math.radians(25) if j % 2 == 0 else math.radians(-25))
            j2_len = 40 + 25 * max(0, math.cos(t * 11 + j * 4.1) ** 5)
            tx, ty = jx + j2_len * math.cos(j2_angle), jy + j2_len * math.sin(j2_angle)
            draw.line((jx, jy, tx, ty), fill=(255, 30, 30), width=2)
        sweep_angle = (t * 120) % 360
        draw.pieslice((cx-100, cy-100, cx+100, cy+100), sweep_angle, sweep_angle+30, outline=None, fill=(20, 0, 0))
        draw.text((25, 300), f"[!] SECURITY IDLE ({int(max(0, SCREEN_OFF_TIMEOUT - (time.time() - station_state['last_seen_ts'])))}s)", font=font_sm, fill=(255, 50, 50))

    else:
        pct = station_state["face_pct"]
        bar_color = (0, 95, 45) if station_state["face_locked"] else (55, 30, 15)
        draw.rectangle((0, 0, 240, 26), fill=bar_color)
        status_str = (
            f"[解鎖] {station_state['auth_user']} ({pct:.0f}%)"
            if station_state["face_locked"]
            else f"[鎖定] {pct:.0f}% ({int(max(0, SPIDER_IDLE_TIMEOUT - (time.time() - station_state['last_seen_ts'])))}s)"
        )
        draw.text((6, 5), status_str, font=font_sm, fill=(255, 255, 255))

        now = datetime.now()
        draw.text((10, 30), now.strftime("%H:%M:%S"), font=font_xl, fill=(0, 255, 255))
        draw.text((10, 58), f"{now.strftime('%m-%d')} 內湖 | 更新:{station_state['env_updated_at']}", font=font_sm, fill=(140, 175, 210))

        if cam_preview is not None:
            img.paste(cam_preview.resize((76, 56)), (154, 32))
            draw.rectangle((154, 32, 230, 88), outline=(50, 255, 50) if station_state["face_locked"] else (100, 100, 120), width=2)

        draw.rectangle((8, 94, 232, 186), fill=(14, 24, 40), outline=(0, 130, 190), width=1)
        draw.text((14, 99), f"[地點] 台北內湖: {station_state['weather_desc']}", font=font_md, fill=(255, 220, 80))
        draw.text((14, 122), f"[氣溫] {station_state['temp']}°C", font=font_sm, fill=(240, 240, 240))
        draw.text((125, 122), f"[濕度] {station_state['hum']}%", font=font_sm, fill=(100, 220, 255))
        draw.text((14, 143), f"[空品] AQI:{station_state['aqi']}", font=font_sm, fill=(140, 255, 150))
        draw.text((125, 143), f"[網路] {station_state['ping_ms']}ms", font=font_sm, fill=(240, 240, 240))
        draw.text((14, 164), f"[主機] {station_state['cpu_temp']:.1f}°C", font=font_sm, fill=(200, 190, 160))

        act_a = sum(1 for a in station_state["alarms"] if a["active"])
        act_t = sum(1 for t in station_state["timers"] if t["active"])
        if act_a or act_t:
            draw.text((125, 164), f"[鬧鐘]{act_a} [計時]{act_t}", font=font_sm, fill=(255, 220, 100))

        mic_lvl = station_state["mic_level"]
        voice_auth = is_voice_authorized()
        is_rec = voice_auth and ((mic_lvl >= station_state["mic_trigger_thresh"]) or ("收音" in station_state["mic_status"]))
        draw.rectangle((8, 192, 232, 290), fill=(12, 18, 32), outline=(0, 255, 150) if is_rec else (0, 180, 255) if voice_auth else (90, 60, 60), width=1)
        draw.text((14, 197), f"[收音] {station_state['mic_status']}", font=font_sm, fill=(80, 255, 150) if is_rec else (0, 230, 255) if voice_auth else (255, 120, 120))

        fill_w = int(210 * min(1.0, mic_lvl / 100.0))
        if fill_w > 0:
            draw.rectangle((14, 216, 14 + fill_w, 224), fill=(110, 110, 130) if not voice_auth else (0, 255, 120) if mic_lvl < 60 else (255, 200, 0))
        thresh_x = 14 + int(210 * (station_state["mic_trigger_thresh"] / 100.0))
        draw.line((thresh_x, 214, thresh_x, 226), fill=(255, 80, 80), width=2)

        for i in range(16):
            bh = int(min(26, max(2, station_state["mic_bars"][i])))
            bx = 16 + i * 13
            col = (int(50 + 200 * (i / 16)), int(255 - 80 * (i / 16)), 255) if voice_auth else (80, 85, 105)
            draw.rectangle((bx, 258 - bh, bx + 9, 258), fill=col)

        draw.text((14, 266), f"[聽辨] {station_state['last_heard'][:14]}", font=font_sm, fill=(255, 235, 120))
        draw.rectangle((0, 295, 240, 320), fill=(20, 20, 30))
        draw.text((6, 299), "[空白]簡報 [V]測試 [[]/[]]靈敏 [Q]退", font=font_sm, fill=(180, 180, 200))

    draw.text((140, 5), llm_str, font=font_sm, fill=llm_color)
    backlight.value = True
    try:
        disp.image(img)
    except Exception as e:
        Log.exc(f"TFT 螢幕 SPI 更新異常: {e}", throttle_key="tft_spi", min_interval=10.0)


# ================= 主程式 =================

TG_KB_HELP_TEXT = (
    "📚 【個人知識庫 (Knowledge) 使用指引】\n"
    "━━━━━━━━━━━━━━━━━━\n"
    "1️⃣ 隨手記一筆（存入 tg_notes.md）：\n"
    "   /kb 內湖辦公室門禁密碼是 1234\n\n"
    "2️⃣ 指定檔名存檔（第一行寫檔名，換行寫內容）：\n"
    "   /kb 課表.md\n"
    "   週二下午兩點是電子學實習課。\n\n"
    "3️⃣ 直接上傳檔案：\n"
    "   直接在對話框傳送 .md 或 .txt 檔（上限 512KB），系統會自動入庫並重載。\n\n"
    "4️⃣ 管理指令：\n"
    "   • /kb_list — 查看目前所有知識庫檔案\n"
    "   • /kb_reload — 手動重新整理索引\n"
    "   • /kb_help — 顯示本指引"
)

TG_AGY_HELP_TEXT = (
    "🤖 【Antigravity CLI (AGY) 使用指引與範例】\n"
    "━━━━━━━━━━━━━━━━━━\n"
    "1️⃣ 基本語法：\n"
    "   /agy <要執行的開發、除錯或查詢任務>\n\n"
    "2️⃣ 實用範例：\n"
    "   • /agy 檢查 logs/ollama_ai.log 最近 50 行，整理 ERROR 與修復建議\n"
    "   • /agy 執行全部 unittest 並回報測試結果\n\n"
    "3️⃣ 任務控制指令：\n"
    "   • /agy_status — 查看目前 AGY 執行狀態與耗時\n"
    "   • /agy_stop — 強制中止卡住或逾時的任務\n"
    "   • /agy_help — 顯示本指引"
)


def _get_tg_token() -> str:
    return (
        globals().get("TG_TOKEN")
        or globals().get("TELEGRAM_BOT_TOKEN")
        or os.environ.get("TELEGRAM_BOT_TOKEN", "")
        or ""
    ).strip()


def _tg_reply(text: str, chat_id=None):
    """對齊本專案 send_tg_message(chat_id, text, None)"""
    cid = chat_id if chat_id is not None else globals().get("TG_ALLOWED_CHAT_ID")
    send_tg_message(cid, text, None)


def _register_tg_bot_menu():
    """向 Telegram 註冊左下角官方指令選單 (setMyCommands)"""
    token = _get_tg_token()
    if not token:
        return
    commands = [
        {"command": "images", "description": "🖼️ 開啟本地圖片相簿控制面板"},
        {"command": "kb_help", "description": "📚 個人知識庫使用指引"},
        {"command": "kb_list", "description": "📂 查看知識庫檔案清單"},
        {"command": "kb_reload", "description": "🔄 重新載入知識庫索引"},
        {"command": "agy_help", "description": "🤖 AGY CLI 使用指引與範例"},
        {"command": "agy_status", "description": "📊 查看 AGY 執行狀態"},
        {"command": "agy_stop", "description": "🛑 強制中止 AGY 任務"},
    ]
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/setMyCommands",
            json={"commands": commands},
            timeout=8,
        )
    except Exception as e:
        Log.file_warn(f"Telegram 選單註冊失敗: {e}", throttle_key="tg_menu", min_interval=60.0)


def _handle_tg_knowledge_update(msg: dict, chat_id=None) -> bool:
    """處理 Telegram .txt/.md 檔案、/kb、/kb_list、/kb_reload、/kb_help 與 /agy_help"""
    if not HAS_MEMORY_ENGINE:
        return False

    doc = (msg or {}).get("document")
    if doc:
        fname = os.path.basename((doc.get("file_name") or "").strip())
        ext = os.path.splitext(fname)[1].lower()
        if ext not in (".md", ".txt"):
            return False
        if (doc.get("file_size") or 0) > 512 * 1024:
            _tg_reply("⚠️ 檔案超過 512KB 上限，請精簡後再上傳。", chat_id)
            return True
        try:
            file_id = doc.get("file_id", "")
            r_meta = requests.get(
                f"https://api.telegram.org/bot{_get_tg_token()}/getFile",
                params={"file_id": file_id}, timeout=8,
            )
            r_meta.raise_for_status()
            file_path = r_meta.json()["result"]["file_path"]
            r_file = requests.get(
                f"https://api.telegram.org/file/bot{_get_tg_token()}/{file_path}",
                timeout=12,
            )
            r_file.raise_for_status()
            safe_name = re.sub(r"[^\w\u4e00-\u9fff.\-]", "_", fname)
            os.makedirs(memory_engine.KNOWLEDGE_DIR, exist_ok=True)
            save_path = os.path.join(memory_engine.KNOWLEDGE_DIR, safe_name)
            with open(save_path, "wb") as f:
                f.write(r_file.content)
            f_cnt, c_cnt = memory_engine.reindex_knowledge()
            _tg_reply(
                f"📚 知識庫已更新！\n已存入：{safe_name}\n目前共載入 {f_cnt} 個檔案、{c_cnt} 個段落。",
                chat_id,
            )
            Log.ok(f"📱 [TG 知識庫] 收到檔案 {safe_name}，重載完成 ({f_cnt} 檔 / {c_cnt} 段)")
        except Exception as e:
            _tg_reply(f"❌ 檔案入庫失敗：{e}", chat_id)
        return True

    text = ((msg or {}).get("text") or "").strip()
    if text in ("/kb_help", "/kb", "知識庫指引", "📚 知識庫指引"):
        _tg_reply(TG_KB_HELP_TEXT, chat_id)
        return True

    if text in ("/agy_help", "/agy", "AGY指引", "agy指引", "🤖 AGY指引"):
        _tg_reply(TG_AGY_HELP_TEXT, chat_id)
        return True

    if text == "/kb_list":
        os.makedirs(memory_engine.KNOWLEDGE_DIR, exist_ok=True)
        files = sorted(
            os.path.relpath(fp, memory_engine.KNOWLEDGE_DIR)
            for fp in (
                glob.glob(os.path.join(memory_engine.KNOWLEDGE_DIR, "**", "*.md"), recursive=True)
                + glob.glob(os.path.join(memory_engine.KNOWLEDGE_DIR, "**", "*.txt"), recursive=True)
            )
        )
        body = "\n".join(f"• {fn}" for fn in files) if files else "（目前尚無檔案）"
        _tg_reply(f"📂 個人知識庫清單：\n{body}", chat_id)
        return True

    if text == "/kb_reload":
        f_cnt, c_cnt = memory_engine.reindex_knowledge()
        _tg_reply(f"🔄 知識庫重載完成：共 {f_cnt} 個檔案、{c_cnt} 個段落。", chat_id)
        return True

    if text.startswith("/kb ") or text.startswith("/kb\n"):
        payload = text[3:].strip()
        lines = payload.splitlines()
        first = lines[0].strip()
        if len(lines) >= 2 and re.fullmatch(r"[\w\u4e00-\u9fff.\-]+\.(md|txt)", first, flags=re.IGNORECASE):
            target_name = first
            content = "\n".join(lines[1:]).strip()
        else:
            target_name = "tg_notes.md"
            content = payload
        os.makedirs(memory_engine.KNOWLEDGE_DIR, exist_ok=True)
        save_path = os.path.join(memory_engine.KNOWLEDGE_DIR, target_name)
        with open(save_path, "a", encoding="utf-8") as f:
            f.write(f"\n\n{content}\n")
        f_cnt, c_cnt = memory_engine.reindex_knowledge()
        _tg_reply(
            f"✅ 已寫入知識庫 ({target_name}) 並重載完成！\n目前共 {f_cnt} 個檔案、{c_cnt} 個段落。",
            chat_id,
        )
        return True

    return False


if __name__ == "__main__":
    picam2 = mic_stream = out_stream = None
    disp = fonts = None
    has_tty = False
    old_settings = None
    try:
        print("\033c", end="")
        print(f"{Log.BOLD}{Log.CYAN}{'='*78}")
        print(f" 🚀 AiStation Local Pro [ollama_ai.py V2.10] - 臺灣自然語氣 + 內嵌加速 Edge-TTS")
        print(f"{'='*78}{Log.RESET}\n")
        Log.sys(f"📝 錯誤日誌路徑: {LOG_FILE}")
        Log.sys(
            f"🤖 地端模型: {OLLAMA_MODEL} ({OLLAMA_URL}) | threads={OLLAMA_NUM_THREADS} | keep_alive={OLLAMA_KEEP_ALIVE} | "
            f"OpenCC={'啟用' if _opencc_s2twp else '未安裝'} | FastSearch={'啟用' if (HAS_WEB_TOOLS and OLLAMA_FAST_SEARCH) else '停用'}"
        )
        Log.sys(
            f"🎙️ 語音引擎: STT={STT_ENGINE} | TTS={TTS_ENGINE}({EDGE_TTS_VOICE}, rate={EDGE_TTS_RATE}, lib={'開' if HAS_EDGE_TTS_LIB else 'CLI'}) | "
            f"VAD={'WebRTC(模式' + str(WEBRTC_VAD_MODE) + ')' if (HAS_WEBRTC_VAD and USE_WEBRTC_VAD) else '僅能量門檻'} | UI提示音={'開' if BUZZER_UI_BEEP else '靜音'}"
        )

        db_detector, db_recognizer, known_db = init_face_models_and_db()
        auto_select_audio_devices()
        disp = init_display()
        fonts = load_fonts()

        out_stream = sd.OutputStream(samplerate=48000, channels=2, dtype='int16', callback=audio_out_callback)
        out_stream.start()

        play_local_startup_sound()
        play_startup_animation(disp, fonts)

        threading.Thread(target=weather_and_net_worker, name="WeatherNet", daemon=True).start()
        threading.Thread(target=alarm_timer_daemon, name="AlarmTimer", daemon=True).start()
        refresh_precomputed_briefings()
        warmup_ollama_async()
        if HAS_MEMORY_ENGINE:
            threading.Thread(target=memory_engine.reindex_knowledge, name="KnowledgeIndex", daemon=True).start()
        if HAS_SHERPA_VOICE and USE_SHERPA_KWS:
            threading.Thread(target=kws_daemon, name="SherpaKWS", daemon=True).start()
        if HAS_SHERPA_VOICE and STT_ENGINE in ("sherpa", "offline"):
            threading.Thread(target=sherpa_voice.init_sensevoice, name="SherpaASRInit", daemon=True).start()

        if TG_TOKEN:
            threading.Thread(target=tg_polling_worker, name="TGPolling", daemon=True).start()
        else:
            Log.warn("未設定 TELEGRAM_BOT_TOKEN，已跳過遠端控制面板載入。")

        picam2 = Picamera2()
        config = picam2.create_video_configuration(main={"size": (640, 480), "format": "BGR888"})
        picam2.configure(config)
        picam2.start()

        threading.Thread(target=camera_daemon, args=(picam2,), name="CameraDaemon", daemon=True).start()

        mic_stream = sd.InputStream(callback=audio_in_callback, channels=1, samplerate=48000, dtype='float32', blocksize=2048)
        mic_stream.start()

        play_tone(1200, 0.06)
        play_tone(1800, 0.12)
        Log.ok("系統啟動成功！臺灣自然語氣與極速低延遲核心已就緒。")

        try:
            old_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
            has_tty = True
        except Exception as e:
            Log.file_warn(f"TTY cbreak 模式未啟用: {e}")

        loop_counter = 0
        term_w = 100

        while station_state["running"]:
            now = time.time()
            loop_counter += 1

            if loop_counter % 30 == 1:
                try:
                    term_w = shutil.get_terminal_size((100, 24)).columns
                except Exception:
                    term_w = 100

            if (
                station_state["mode"] == "INFO_CARD"
                and not station_state["speaking"]
                and station_state["card_hold_until"] > 0.0
                and now >= station_state["card_hold_until"]
            ):
                station_state["card_hold_until"] = 0.0
                station_state["mode"] = "DASHBOARD"
            elif (
                station_state["mode"] == "EMOTION"
                and not station_state["speaking"]
                and station_state.get("emotion_until", 0.0) > 0.0
                and now >= station_state["emotion_until"]
            ):
                station_state["emotion"] = None
                station_state["emotion_start_ts"] = 0.0
                station_state["emotion_until"] = 0.0
                station_state["mode"] = "DASHBOARD"
            elif (
                station_state["mode"] == "IMAGE_VIEW"
                and not station_state["speaking"]
                and station_state.get("image_until", 0.0) > 0.0
                and now >= station_state["image_until"]
            ):
                station_state["image_frame"] = None
                station_state["image_until"] = 0.0
                station_state["image_caption"] = ""
                station_state["mode"] = "DASHBOARD"

            if station_state.get("waiting_command") and now - station_state.get("command_ts", 0) > 17.5:
                station_state["waiting_command"] = False
                Log.warn("等待指令已逾時，自動取消。")
                play_tone(1200, 0.09)
                speak_async("未聽到指令，已為您取消。")

            if has_tty and select.select([sys.stdin], [], [], 0)[0]:
                c = sys.stdin.read(1)
                if c:
                    if c == '\x1b' and select.select([sys.stdin], [], [], 0.01)[0]:
                        c += sys.stdin.read(2)

                    if c in ['c', 'C', 's', 'S']:
                        if station_state.get("ringing_type"):
                            station_state["ringing_type"] = None
                            Log.ok("手動停止響鈴")
                        elif station_state.get("waiting_command"):
                            station_state["waiting_command"] = False
                            play_tone(1200, 0.09)
                            speak_async("已取消。")
                        elif station_state["mode"] == "INFO_CARD":
                            station_state["card_hold_until"] = 0.0
                            station_state["mode"] = "DASHBOARD"
                        elif station_state["mode"] == "EMOTION":
                            station_state["emotion"] = None
                            station_state["emotion_start_ts"] = 0.0
                            station_state["emotion_until"] = 0.0
                            station_state["mode"] = "DASHBOARD"
                        elif station_state["mode"] == "IMAGE_VIEW":
                            station_state["image_frame"] = None
                            station_state["image_until"] = 0.0
                            station_state["image_caption"] = ""
                            station_state["mode"] = "DASHBOARD"
                    elif c in ['q', 'Q']:
                        break
                    elif c == ' ':
                        station_state["last_seen_ts"] = now
                        set_screen_power(True)
                        threading.Thread(target=handle_voice_command, args=("簡報系統與環境",), name="KeyBriefing", daemon=True).start()
                    elif c in ['v', 'V']:
                        if not station_state["recognizing_wake"] and not station_state["speaking"] and not station_state.get("ai_busy"):
                            play_tone(1600, 0.05)
                            station_state["voice_cmd_chunks"].clear()
                            station_state["force_record_frames"] = VOICE_FORCE_FRAMES
                            status_led_red.value = True
                    elif c in ['+', '=']:
                        station_state["sim_threshold"] = min(0.70, station_state["sim_threshold"] + 0.02)
                    elif c in ['-', '_']:
                        station_state["sim_threshold"] = max(0.28, station_state["sim_threshold"] - 0.02)
                    elif c == '[':
                        station_state["mic_trigger_thresh"] = max(4.0, station_state["mic_trigger_thresh"] - 2.0)
                    elif c == ']':
                        station_state["mic_trigger_thresh"] = min(65.0, station_state["mic_trigger_thresh"] + 2.0)

            frame_rgb = station_state.get("latest_frame_rgb")
            frame_ts = station_state.get("latest_frame_ts", 0)
            is_fresh = (now - frame_ts < 2.0)

            if is_fresh and frame_rgb is not None:
                if loop_counter % (3 if station_state["screen_on"] else 4) == 0:
                    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                    try:
                        _, faces = db_detector.detect(frame_bgr)
                        is_frame_auth, cand_name, score, pct, best_box = verify_face_identity(frame_bgr, faces, db_recognizer, known_db)
                        station_state["raw_candidate"], station_state["face_score"], station_state["face_pct"] = cand_name, score, pct
                        station_state["last_best_box"] = best_box
                        station_state["vote_window"].append(1 if is_frame_auth else 0)
                    except Exception as e:
                        Log.exc(f"主迴圈人臉偵測異常: {e}", throttle_key="main_face", min_interval=10.0)
                        station_state["vote_window"].append(0)
            else:
                station_state["vote_window"].append(0)

            is_frame_auth = (station_state["raw_candidate"] == station_state["auth_user"])
            cand_name, pct, best_box = station_state["raw_candidate"], station_state["face_pct"], station_state.get("last_best_box")

            auth_found = (sum(station_state["vote_window"]) >= 2)
            if auth_found and is_frame_auth:
                station_state["auth_user"] = cand_name
            status_led_green.value = auth_found

            if auth_found:
                station_state["face_locked"] = True
                station_state["last_seen_ts"] = station_state["last_auth_face_ts"] = now
                if station_state["mode"] not in ("RADAR", "INFO_CARD", "EMOTION", "IMAGE_VIEW"):
                    station_state["mode"] = "DASHBOARD"
                _today = datetime.now().strftime("%Y-%m-%d")
                if 6 <= datetime.now().hour < 11 and station_state.get("last_morning_brief_date") != _today and not station_state["speaking"]:
                    station_state["last_morning_brief_date"] = _today
                    _wd = ("一", "二", "三", "四", "五", "六", "日")[datetime.now().weekday()]
                    _in = f"室內 {station_state['indoor_temp']} 度、濕度 {station_state['indoor_hum']}%，" if station_state.get("indoor_temp") is not None else ""
                    speak_async(f"早安劉老師，今天是{datetime.now().strftime('%m月%d日')}星期{_wd}。{_in}內湖室外{station_state['weather_desc']} {station_state['temp']}度，空品{station_state['aqi_status']}。")

                if station_state["last_heard"] == "等待解鎖...":
                    station_state["last_heard"] = "已解鎖！"
                if not station_state["screen_on"]:
                    set_screen_power(True)
                if station_state["continuous_seen_start"] == 0.0:
                    station_state["continuous_seen_start"] = now

                if station_state["presence"] == "AWAY" and (now - station_state["continuous_seen_start"]) >= CONFIRM_PRESENCE_SEC:
                    station_state["presence"] = "WORKING"
                    station_state["work_session_start"], station_state["reminded_pomodoro"] = now, False
                    play_tone(1500, 0.05)
                    threading.Thread(target=handle_voice_command, args=("我剛入座",), name="WelcomeVoice", daemon=True).start()
                elif station_state["presence"] == "WORKING" and (now - station_state["work_session_start"] >= POMODORO_REMIND) and not station_state["reminded_pomodoro"]:
                    station_state["reminded_pomodoro"] = True
                    threading.Thread(target=handle_voice_command, args=("一小時休息",), name="PomodoroVoice", daemon=True).start()
            else:
                station_state["face_locked"] = False
                station_state["continuous_seen_start"] = 0.0
                idle_duration = now - station_state["last_seen_ts"]
                if (
                    not station_state["speaking"]
                    and not station_state.get("ai_busy")
                    and not station_state.get("waiting_command")
                ):
                    if idle_duration >= SCREEN_OFF_TIMEOUT:
                        if station_state["screen_on"]:
                            enter_screen_sleep(disp)
                    elif idle_duration >= SPIDER_IDLE_TIMEOUT and station_state["screen_on"] and station_state["mode"] != "IMAGE_VIEW":
                        station_state["mode"] = "SPIDER"
                if station_state["presence"] == "WORKING" and idle_duration >= AWAY_TIMEOUT:
                    station_state["presence"] = "AWAY"

            lock_icon = f"{Log.GREEN}🟢{Log.RESET}" if auth_found else f"{Log.YELLOW}🟡{Log.RESET}"
            mic_lvl = station_state["mic_level"]
            bar_len = int(min(8, round(mic_lvl / 12.5)))
            mic_bar_str = f"{Log.GREEN if is_voice_authorized() else Log.YELLOW}{'█' * bar_len}{Log.RESET}{'░' * (8 - bar_len)}"

            llm_char = f"🟢[{OLLAMA_MODEL}]" if station_state["ollama_ok"] else f"🔴[{OLLAMA_MODEL}:OFF]"
            agy_tag = f" | {Log.MAGENTA}AGY:RUN{Log.RESET}" if agy_state["running"] else ""
            md_str = (
                f"{Log.MAGENTA}SPIDER({int(max(0, SCREEN_OFF_TIMEOUT - (now - station_state['last_seen_ts'])))}s){Log.RESET}"
                if station_state["mode"] == "SPIDER" else f"視覺({pct:3.0f}%)"
            )

            sys.stdout.write(
                f"\r\033[K{lock_icon}{md_str} | LLM:{llm_char}{agy_tag} | 🎤收音:{mic_bar_str}{mic_lvl:3.0f}% | 💬聽辨:{Log.CYAN}{station_state['last_heard'][:14]}{Log.RESET}"[:term_w]
            )
            sys.stdout.flush()

            if station_state["screen_on"]:
                if frame_rgb is not None and is_fresh:
                    preview_rgb = frame_rgb.copy()
                    if best_box is not None and station_state["mode"] == "DASHBOARD":
                        bx, by, bw, bh = best_box
                        cv2.rectangle(preview_rgb, (bx, by), (bx+bw, by+bh), (0, 255, 0) if auth_found else (255, 50, 50), 6)
                    cam_img = Image.fromarray(preview_rgb)
                else:
                    cam_img = None
                render_tft_screen(disp, fonts, cam_preview=cam_img)
                time.sleep(0.06)
            else:
                time.sleep(0.12)

    except KeyboardInterrupt:
        print()
        Log.sys("收到 KeyboardInterrupt，準備安全關機...")
    except Exception as e:
        print()
        Log.exc(f"主程式執行期異常: {e}")
    finally:
        station_state["running"] = False
        stop_agy_task()
        if music_state["thread"] and music_state["thread"].is_alive():
            music_state["stop_event"].set()
        try:
            _tg_session.close()
        except Exception:
            pass

        print("\n" + "="*78)
        Log.sys("🧹 執行關閉程序與釋放硬體資源...")

        if out_stream is not None and disp is not None and fonts is not None:
            play_local_shutdown_sound()
            play_shutdown_animation(disp, fonts)
            time.sleep(1.2)

        if has_tty and old_settings is not None:
            try:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
            except Exception:
                pass
        if out_stream is not None:
            try:
                out_stream.stop()
                out_stream.close()
            except Exception:
                pass
        if mic_stream is not None:
            try:
                mic_stream.stop()
                mic_stream.close()
            except Exception:
                pass
        if picam2 is not None:
            try:
                picam2.stop()
            except Exception:
                pass
        for pin in [backlight, status_led_red, status_led_blue, status_led_green]:
            try:
                pin.value = False
                pin.deinit()
            except Exception:
                pass
        try:
            buzzer.duty_cycle = 0
            buzzer.deinit()
        except Exception:
            pass
        Log.ok("AiStation Local Pro [ollama_ai.py V2.10] 已安全關機。")
        _file_logger.info("AiStation Local Pro [ollama_ai.py V2.10] 正常結束。")
