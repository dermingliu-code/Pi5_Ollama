import importlib.util
import os
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


def _install_fake_hardware_modules():
    """在匯入 ollama_ai.py 前注入假硬體與外部套件，避免初始化 GPIO / SPI / 相機"""
    class _DummyObj:
        def __init__(self, *args, **kwargs):
            pass

        def __getattr__(self, name):
            return _DummyObj()

        def __call__(self, *args, **kwargs):
            return _DummyObj()

    def _make_mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    if "dotenv" not in sys.modules:
        _make_mod("dotenv", load_dotenv=lambda *a, **kw: False)

    # 假 GPIO / SPI / PWM
    _make_mod("board", D6=6, D12=12, D13=13, D17=17, D22=22, D24=24, D26=26, D27=27, SPI=lambda: _DummyObj())

    class _FakeDirection:
        OUTPUT = 1

    _make_mod("digitalio", DigitalInOut=_DummyObj, Direction=_FakeDirection)
    _make_mod("pwmio", PWMOut=_DummyObj)

    # 假 OpenCV（支援現場畫面拍照與 JPEG 編碼流程）
    class _FakeEncodedBuf:
        def tobytes(self):
            return b"\xff\xd8\xffFAKE_JPEG_DATA\xff\xd9"

    _make_mod(
        "cv2",
        COLOR_RGB2BGR=4,
        IMWRITE_JPEG_QUALITY=1,
        ROTATE_180=1,
        cvtColor=lambda img, code: img,
        rectangle=lambda img, pt1, pt2, color, thickness: img,
        imencode=lambda ext, img, params=None: (True, _FakeEncodedBuf()),
        rotate=lambda img, code: img,
    )

    # 假音訊、影像與 TFT
    _make_mod(
        "sounddevice",
        query_devices=lambda: [],
        default=types.SimpleNamespace(device=[None, None]),
        InputStream=_DummyObj,
        OutputStream=_DummyObj,
    )
    try:
        import PIL.Image  # noqa: F401
        import PIL.ImageDraw  # noqa: F401
        import PIL.ImageFont  # noqa: F401
        import PIL.ImageOps  # noqa: F401
    except ImportError:
        _make_mod("PIL", Image=_DummyObj, ImageDraw=_DummyObj, ImageFont=_DummyObj, ImageOps=_DummyObj)
        _make_mod("PIL.Image", new=lambda *a, **kw: _DummyObj(), fromarray=lambda *a, **kw: _DummyObj())
        _make_mod("PIL.ImageDraw", Draw=lambda *a, **kw: _DummyObj())
        _make_mod("PIL.ImageFont", truetype=lambda *a, **kw: _DummyObj(), load_default=lambda: _DummyObj())
        _make_mod("PIL.ImageOps", contain=lambda *a, **kw: _DummyObj())
    _make_mod("adafruit_rgb_display", st7789=_DummyObj)
    _make_mod("adafruit_rgb_display.st7789", ST7789=_DummyObj)
    _make_mod("picamera2", Picamera2=_DummyObj)


def _load_ollama_ai_module(tmp_dir: str):
    _install_fake_hardware_modules()

    os.environ["TELEGRAM_BOT_TOKEN"] = "fake-tg-token"
    os.environ["TELEGRAM_ALLOWED_CHAT_ID"] = "999999"
    os.environ["OLLAMA_AI_LOG_FILE"] = os.path.join(tmp_dir, "test_ollama_ai.log")
    os.environ["OLLAMA_URL"] = "http://127.0.0.1:11434"
    os.environ["OLLAMA_MODEL"] = "qwen2.5:3b"
    os.environ["OLLAMA_MAX_TEMP"] = "75.0"
    os.environ["OLLAMA_HISTORY_TURNS"] = "3"
    os.environ["OLLAMA_MAX_REPLY_CHARS"] = "120"
    os.environ["OLLAMA_ENABLE_WEB_TOOLS"] = "true"
    os.environ["MOENV_API_KEY"] = "fake-moenv-key-36-chars-xxxxxxxxxxxx"
    os.environ["MOENV_STATIONS"] = "內湖,松山,中山,士林"
    os.environ["VOICE_MAX_SEC"] = "5.2"
    os.environ["VOICE_SILENCE_SEC"] = "0.9"
    os.environ["VOICE_FORCE_RECORD_SEC"] = "3.5"
    os.environ["BUZZER_UI_BEEP"] = "true"

    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    target_path = project_root / "ollama_ai.py"
    if not target_path.exists():
        raise FileNotFoundError(f"找不到 {target_path}，請確認測試腳本位於專案根目錄的 tests/ 下。")

    spec = importlib.util.spec_from_file_location("ollama_ai_v28", str(target_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestOllamaAIV28(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.mod = _load_ollama_ai_module(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.mod.station_state["running"] = False
        cls._tmp.cleanup()

    def setUp(self):
        m = self.mod
        m.SNAPSHOT_DIR = os.path.join(self._tmp.name, "snapshots")
        m.MOENV_API_KEY = "fake-moenv-key-36-chars-xxxxxxxxxxxx"
        m.MOENV_STATIONS = ["內湖", "松山", "中山", "士林"]
        m.OLLAMA_ENABLE_WEB_TOOLS = True
        m.USE_WEBRTC_VAD = True
        m.BUZZER_UI_BEEP = True

        m.station_state["running"] = True
        m.station_state["screen_on"] = True
        m.station_state["mode"] = "DASHBOARD"
        m.station_state["emotion"] = None
        m.station_state["emotion_start_ts"] = 0.0
        m.station_state["emotion_until"] = 0.0
        m.station_state["image_frame"] = None
        m.station_state["image_until"] = 0.0
        m.station_state["image_caption"] = ""
        m.station_state["speaking"] = False
        m.station_state["face_locked"] = True
        m.station_state["volume"] = 3.0
        m.station_state["temp"] = "23.5"
        m.station_state["hum"] = "62"
        m.station_state["pop"] = "15"
        m.station_state["aqi"] = "--"
        m.station_state["pm25"] = "--"
        m.station_state["aqi_status"] = "未知"
        m.station_state["aqi_station"] = "內湖"
        m.station_state["weather_desc"] = "多雲"
        m.station_state["cpu_temp"] = 48.0
        m.station_state["ping_ms"] = "10"
        m.station_state["net_ok"] = True
        m.station_state["ollama_ok"] = True
        m.station_state["waiting_command"] = False
        m.station_state["timers"].clear()
        m.station_state["alarms"].clear()
        m.station_state["ringing_type"] = None
        m.station_state["latest_frame_rgb"] = None
        m.station_state["latest_frame_ts"] = 0.0
        m.station_state["last_best_box"] = None
        m.station_state["pending_delete_music_path"] = ""
        m.station_state["pending_delete_music_until"] = 0.0

        m.music_state["thread"] = None
        m.music_state["proc"] = None
        m.music_state["current_song"] = None
        m.music_state["pending_delete_song"] = None
        m.music_state["playlist"] = []
        m.music_state["idx"] = 0
        m.music_state["stop_event"].set()
        m.music_state["skip_event"].clear()

        with m.agy_lock:
            m.agy_state["running"] = False
            m.agy_state["aborted"] = False
            m.agy_state["proc"] = None
            m.agy_state["start_ts"] = 0.0
            m.agy_state["last_cmd"] = ""

        with m.ollama_history_lock:
            m.ollama_history.clear()

        self.spoken = []
        self._speak_patcher = mock.patch.object(
            m, "speak_async", side_effect=lambda text, **kw: self.spoken.append(text)
        )
        self._tone_patcher = mock.patch.object(m, "play_tone")
        self._speak_patcher.start()
        self._tone_patcher.start()

    def tearDown(self):
        self._speak_patcher.stop()
        self._tone_patcher.stop()

    # -------------------- 1. 音樂控制與未播保護 --------------------
    def test_voice_music_controls_full_and_idle_guards(self):
        """音樂控制：未播時切歌/停止應安全提示；播放中應精準執行上下首、最愛、停止播放與停止音訊"""
        m = self.mod

        self.assertTrue(m.try_execute_voice_control("下一首"))
        self.assertIn("沒有播放中", self.spoken[-1])

        self.assertTrue(m.try_execute_voice_control("上一首"))
        self.assertIn("沒有播放中", self.spoken[-1])

        self.assertTrue(m.try_execute_voice_control("停止播放"))
        self.assertIn("沒有播放中", self.spoken[-1])

        self.assertTrue(m.try_execute_voice_control("現在播什麼"))
        self.assertIn("沒有播放中", self.spoken[-1])

        fake_thread = mock.MagicMock()
        fake_thread.is_alive.return_value = True
        fake_proc = mock.MagicMock()
        song_path = os.path.join(self._tmp.name, "V28Song.mp3")
        Path(song_path).write_bytes(b"fake-mp3")

        m.music_state["thread"] = fake_thread
        m.music_state["proc"] = fake_proc
        m.music_state["stop_event"].clear()
        m.music_state["current_song"] = song_path
        m.music_state["playlist"] = [song_path]
        m.music_state["idx"] = 2

        self.assertTrue(m.try_execute_voice_control("現在播什麼"))
        self.assertIn("V28Song", self.spoken[-1])

        self.assertTrue(m.try_execute_voice_control("下一首"))
        self.assertTrue(m.music_state["skip_event"].is_set())
        fake_proc.kill.assert_called()

        m.music_state["skip_event"].clear()
        self.assertTrue(m.try_execute_voice_control("上一首"))
        self.assertEqual(m.music_state["idx"], 0)
        self.assertTrue(m.music_state["skip_event"].is_set())

        self.assertTrue(m.try_execute_voice_control("加入最愛"))
        self.assertTrue(m.music_state["current_song"].endswith("V28Song_FAV.mp3"))
        self.assertTrue(os.path.exists(m.music_state["current_song"]))

        self.assertTrue(m.try_execute_voice_control("停止播放"))
        self.assertTrue(m.music_state["stop_event"].is_set())
        self.assertIn("音樂已停止", self.spoken[-1])

        m.station_state["ringing_type"] = "TIMER"
        self.assertTrue(m.try_execute_voice_control("停止音訊"))
        self.assertIsNone(m.station_state["ringing_type"])
        self.assertIn("全面停止", self.spoken[-1])

    def test_voice_play_music_checks_mp3_folder(self):
        """語音「播放音樂」：資料夾無檔案時應提示無 MP3，而非誤報播放中"""
        m = self.mod
        with mock.patch.object(m.glob, "glob", return_value=[]):
            self.assertTrue(m.try_execute_voice_control("播放音樂"))
            self.assertIn("沒有 MP3", self.spoken[-1])

    # -------------------- 2. 音量步進與指定數值 --------------------
    def test_voice_volume_step_and_explicit_target(self):
        """音量控制：0.25 步進上下限，以及直接語音指定數值並對齊 0.25"""
        m = self.mod

        m.station_state["volume"] = 9.75
        self.assertTrue(m.try_execute_voice_control("音量加"))
        self.assertEqual(m.station_state["volume"], 10.0)
        self.assertTrue(m.try_execute_voice_control("大聲一點"))
        self.assertEqual(m.station_state["volume"], 10.0)
        self.assertIn("最大值", self.spoken[-1])

        m.station_state["volume"] = 0.5
        self.assertTrue(m.try_execute_voice_control("音量減"))
        self.assertEqual(m.station_state["volume"], 0.25)
        self.assertTrue(m.try_execute_voice_control("小聲一點"))
        self.assertEqual(m.station_state["volume"], 0.25)
        self.assertIn("最小值", self.spoken[-1])

        self.assertTrue(m.try_execute_voice_control("音量設為 5.2"))
        self.assertEqual(m.station_state["volume"], 5.25)
        self.assertIn("5.25", self.spoken[-1])

        self.assertTrue(m.try_execute_voice_control("音量調到 15"))
        self.assertEqual(m.station_state["volume"], 10.0)

    # -------------------- 3. 冒號鬧鐘與中文鬧鐘 --------------------
    def test_voice_alarm_colon_and_chinese_formats(self):
        """鬧鐘面板：同時支援半形/全形冒號時間與中文時間，以及查看與取消"""
        m = self.mod

        self.assertTrue(m.try_execute_voice_control("設 07:30 鬧鐘"))
        self.assertEqual(m.station_state["alarms"][-1]["time"], "07:30")

        self.assertTrue(m.try_execute_voice_control("設 08：05 鬧鐘"))
        self.assertEqual(m.station_state["alarms"][-1]["time"], "08:05")

        self.assertTrue(m.try_execute_voice_control("設下午三點半鬧鐘"))
        self.assertEqual(m.station_state["alarms"][-1]["time"], "15:30")

        self.assertTrue(m.try_execute_voice_control("查看鬧鐘"))
        self.assertIn("07:30", self.spoken[-1])
        self.assertIn("15:30", self.spoken[-1])

        m.station_state["ringing_type"] = "ALARM"
        self.assertTrue(m.try_execute_voice_control("取消鬧鐘"))
        self.assertEqual(len(m.station_state["alarms"]), 0)
        self.assertIsNone(m.station_state["ringing_type"])

    # -------------------- 4. 計時面板 --------------------
    def test_voice_timer_set_check_and_cancel(self):
        """計時面板：支援新增、+分鐘快捷語句、查詢與取消"""
        m = self.mod

        self.assertTrue(m.try_execute_voice_control("加5分鐘"))
        self.assertEqual(len(m.station_state["timers"]), 1)

        self.assertTrue(m.try_execute_voice_control("查看計時"))
        self.assertIn("1 個計時器", self.spoken[-1])

        m.station_state["ringing_type"] = "TIMER"
        self.assertTrue(m.try_execute_voice_control("取消計時"))
        self.assertEqual(len(m.station_state["timers"]), 0)
        self.assertIsNone(m.station_state["ringing_type"])

    # -------------------- 5. AGY 語音指令 --------------------
    def test_voice_agy_status_and_stop(self):
        """AGY 語音指令：查詢待命/執行中狀態，並支援語音中止任務"""
        m = self.mod

        self.assertTrue(m.try_execute_voice_control("AGY狀態"))
        self.assertIn("待命中", self.spoken[-1])

        with m.agy_lock:
            m.agy_state["running"] = True
            m.agy_state["start_ts"] = time.time() - 12

        self.assertTrue(m.try_execute_voice_control("助理狀態"))
        self.assertIn("執行中", self.spoken[-1])

        with mock.patch.object(m, "stop_agy_task", return_value=True) as mock_stop_agy:
            self.assertTrue(m.try_execute_voice_control("中止任務"))
            mock_stop_agy.assert_called_once()
            self.assertIn("已中止", self.spoken[-1])

    # -------------------- 6. MOENV list JSON 與 Open-Meteo 備援 --------------------
    def test_moenv_list_json_dict_json_and_fallback(self):
        """MOENV 解析：相容 list 與 dict(records) 兩種 JSON，失敗時自動降級 Open-Meteo"""
        m = self.mod

        resp_list = mock.MagicMock(ok=True)
        resp_list.json.return_value = [
            {"sitename": "基隆", "aqi": "25", "pm2.5": "6", "status": "良好"},
            {"sitename": "松山", "aqi": "46", "pm2.5": "13", "status": "良好"},
        ]
        with mock.patch.object(m.requests, "get", return_value=resp_list):
            self.assertTrue(m.fetch_moenv_aqi())
        self.assertEqual(m.station_state["aqi_station"], "松山")
        self.assertEqual(m.station_state["aqi"], "46")
        self.assertEqual(m.station_state["pm25"], "13")

        self.assertTrue(m.try_execute_voice_control("空氣品質"))
        self.assertIn("松山", self.spoken[-1])
        self.assertIn("46", self.spoken[-1])

        resp_dict = mock.MagicMock(ok=True)
        resp_dict.json.return_value = {
            "records": [{"SiteName": "士林", "AQI": "58", "PM2.5": "18", "Status": "普通"}]
        }
        with mock.patch.object(m.requests, "get", return_value=resp_dict):
            self.assertTrue(m.fetch_moenv_aqi())
        self.assertEqual(m.station_state["aqi_station"], "士林")
        self.assertEqual(m.station_state["aqi"], "58")

        resp_om = mock.MagicMock(ok=True)
        resp_om.json.return_value = {"current": {"us_aqi": 38.4, "pm2_5": 9.6}}

        def _side_effect(url, timeout=None):
            if "moenv.gov.tw" in url:
                raise RuntimeError("MOENV timeout")
            return resp_om

        with mock.patch.object(m.requests, "get", side_effect=_side_effect):
            self.assertTrue(m.fetch_moenv_aqi())
        self.assertEqual(m.station_state["aqi_station"], "內湖備援")
        self.assertEqual(m.station_state["aqi"], "38")
        self.assertEqual(m.station_state["pm25"], "9.6")

    # -------------------- 7. 現場畫面、螢幕與系統狀態 --------------------
    def test_voice_snapshot_screen_and_status(self):
        """現場畫面、螢幕喚醒/休眠與系統狀態整合驗證"""
        m = self.mod
        m.station_state["latest_frame_rgb"] = np.zeros((480, 640, 3), dtype=np.uint8)
        m.station_state["latest_frame_ts"] = time.time()

        with mock.patch.object(m.requests, "post", return_value=mock.MagicMock(ok=True)) as mock_post:
            self.assertTrue(m.try_execute_voice_control("現場畫面"))
        mock_post.assert_called_once()
        self.assertIn("Telegram", self.spoken[-1])

        m.station_state["screen_on"] = False
        self.assertTrue(m.try_execute_voice_control("螢幕喚醒"))
        self.assertTrue(m.station_state["screen_on"])

        with mock.patch.object(m.threading, "Timer") as mock_timer:
            self.assertTrue(m.try_execute_voice_control("關閉螢幕"))
            mock_timer.call_args.args[1]()
        self.assertFalse(m.station_state["screen_on"])

        self.assertTrue(m.try_execute_voice_control("系統狀態"))
        self.assertIn("23.5", self.spoken[-1])

    # -------------------- 8. Ollama 多輪記憶與過熱保護 --------------------
    def test_ollama_multi_turn_memory_and_overheat_guard(self):
        """Ollama /api/chat 多輪記憶、清除記憶與 CPU 過熱保護"""
        m = self.mod
        payloads = []

        def _fake_post(url, json=None, timeout=None):
            payloads.append(json)
            resp = mock.MagicMock(ok=True)
            resp.json.return_value = {
                "message": {"content": "<think>內部思考</think>**回覆內容**"},
                "load_duration": 0,
                "eval_duration": 1_000_000_000,
                "eval_count": 10,
            }
            return resp

        with mock.patch.object(m.requests, "post", side_effect=_fake_post):
            r1 = m.ask_local_ollama("第一題")
            self.assertEqual(r1, "回覆內容")
            m.ask_local_ollama("第二題")

        self.assertEqual(len(payloads[1]["messages"]), 4)
        self.assertTrue(m.try_execute_voice_control("清除記憶"))
        with m.ollama_history_lock:
            self.assertEqual(len(m.ollama_history), 0)

        m.station_state["cpu_temp"] = 78.0
        with mock.patch.object(m.requests, "post") as mock_post:
            reply = m.ask_local_ollama("測試過熱")
        mock_post.assert_not_called()
        self.assertIn("暫停地端推理", reply)

    # -------------------- 9. WebRTC VAD 人聲偵測 --------------------
    def test_webrtc_vad_speech_detection_and_bypass(self):
        """WebRTC VAD：靜音回傳 False、人聲回傳 True、雜音回傳 False，關閉時自動旁路"""
        m = self.mod
        fake_vad = mock.MagicMock()

        with mock.patch.object(m, "_webrtc_vad", fake_vad):
            silent = np.zeros(2048, dtype=np.float32)
            self.assertFalse(m._is_webrtc_speech(silent))
            fake_vad.is_speech.assert_not_called()

            signal = np.full(2048, 0.01, dtype=np.float32)
            fake_vad.is_speech.return_value = True
            self.assertTrue(m._is_webrtc_speech(signal))
            fake_vad.is_speech.assert_called()

            fake_vad.is_speech.reset_mock()
            fake_vad.is_speech.return_value = False
            self.assertFalse(m._is_webrtc_speech(signal))

            m.USE_WEBRTC_VAD = False
            self.assertTrue(m._is_webrtc_speech(silent))

    # -------------------- 10. web_tools 語音直達 --------------------
    def test_voice_web_tools_direct_stock_and_news(self):
        """web_tools 語音直達：短句股價與新聞直接播報，長句放行交由 Ollama 處理"""
        m = self.mod
        fake_wt = mock.MagicMock()
        fake_wt.quick_stock_voice_query.return_value = "2330.TW 最新價格 1050.00，較前日上漲 15.00 點。"
        fake_wt.get_taiwan_news.return_value = "第1則，樹莓派 AI 應用大爆發。"

        with mock.patch.object(m, "HAS_WEB_TOOLS", True), mock.patch.object(m, "web_tools", fake_wt):
            self.assertTrue(m.try_execute_voice_control("台積電股價"))
            fake_wt.quick_stock_voice_query.assert_called_once_with("台積電股價")
            self.assertIn("1050.00", self.spoken[-1])

            self.assertTrue(m.try_execute_voice_control("科技新聞"))
            fake_wt.get_taiwan_news.assert_called_with(category="tech", limit=3)
            self.assertIn("樹莓派 AI", self.spoken[-1])

            self.assertTrue(m.try_execute_voice_control("財經新聞"))
            fake_wt.get_taiwan_news.assert_called_with(category="finance", limit=3)

            self.assertFalse(m.try_execute_voice_control("幫我查一下台積電今天的股價表現並分析趨勢"))

    # -------------------- 11. SearXNG Tool Calling 預檢 --------------------
    def test_ollama_web_tool_calling_searxng(self):
        """Tool Calling 預檢：一般聊天略過預檢；含「搜尋」關鍵字時自動呼叫 SearXNG 並寫入 messages"""
        m = self.mod
        base_msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "你好"},
        ]

        fake_wt = mock.MagicMock()
        fake_wt.WEB_TOOLS_SCHEMA = [{"type": "function", "function": {"name": "search_web_searxng"}}]
        fake_wt.TOOL_DISPATCH = {
            "search_web_searxng": lambda args: f"1. 搜尋結果({args.get('query')})：樹莓派 5 採用 BCM2712。"
        }

        with mock.patch.object(m, "HAS_WEB_TOOLS", True), mock.patch.object(m, "web_tools", fake_wt):
            with mock.patch.object(m.requests, "post") as mock_post:
                out = m._resolve_web_tools_if_needed(base_msgs, "什麼是歐姆定律")
            mock_post.assert_not_called()
            self.assertEqual(out, base_msgs)

            resp_tool = mock.MagicMock(ok=True)
            resp_tool.json.return_value = {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "search_web_searxng",
                                "arguments": {"query": "樹莓派 5 特色"},
                            }
                        }
                    ],
                }
            }
            with mock.patch.object(m.requests, "post", return_value=resp_tool) as mock_post:
                enriched = m._resolve_web_tools_if_needed(base_msgs, "幫我搜尋一下樹莓派 5 的特色")

            mock_post.assert_called_once()
            self.assertEqual(len(enriched), 4)
            self.assertEqual(enriched[-1]["role"], "tool")
            self.assertEqual(enriched[-1]["name"], "search_web_searxng")
            self.assertIn("BCM2712", enriched[-1]["content"])

    # -------------------- 12. 「老法師」喚醒詞與黃金節奏 --------------------
    def test_wake_word_laofashi_and_v27_timing(self):
        """喚醒詞「老法師」與黃金節奏參數驗證"""
        m = self.mod

        self.assertIn("老法師", m.WAKE_WORDS)
        self.assertNotIn("小愛", m.WAKE_WORDS)
        self.assertAlmostEqual(m.VOICE_MAX_SEC, 5.2, places=1)
        self.assertAlmostEqual(m.VOICE_SILENCE_SEC, 0.9, places=1)
        self.assertAlmostEqual(m.VOICE_FORCE_RECORD_SEC, 3.5, places=1)

        m.handle_voice_command("老法師 系統狀態")
        self.assertIn("內湖目前", self.spoken[-1])

    # -------------------- 13. [V2.8 新增] BUZZER_UI_BEEP 靜音開關 --------------------
    def test_buzzer_ui_beep_mute_and_alarm_bypass(self):
        """BUZZER_UI_BEEP=false 時日常提示音靜音；is_alarm=True 與計時器響鈴仍正常發聲"""
        m = self.mod

        class _RecorderBuzzer:
            def __init__(self):
                self.freqs = []
                self.duties = []

            @property
            def frequency(self):
                return self.freqs[-1] if self.freqs else 0

            @frequency.setter
            def frequency(self, val):
                self.freqs.append(val)

            @property
            def duty_cycle(self):
                return self.duties[-1] if self.duties else 0

            @duty_cycle.setter
            def duty_cycle(self, val):
                self.duties.append(val)

        rec_buzzer = _RecorderBuzzer()
        self._tone_patcher.stop()
        try:
            def _fast_sleep(sec):
                if sec >= 0.5:
                    m.station_state["ringing_type"] = None

            with mock.patch.object(m, "buzzer", rec_buzzer), mock.patch.object(m.time, "sleep", side_effect=_fast_sleep):
                # 1. 關閉 UI 提示音 -> 日常喚醒/操作嗶聲不應觸發蜂鳴器
                m.BUZZER_UI_BEEP = False
                m.play_tone(1800, 0.06)
                self.assertEqual(rec_buzzer.freqs, [])
                self.assertEqual(rec_buzzer.duties, [])

                # 2. 關閉 UI 提示音 -> is_alarm=True 仍正常發聲
                m.play_tone(2500, 0.1, is_alarm=True)
                self.assertEqual(rec_buzzer.freqs, [2500])
                self.assertEqual(rec_buzzer.duties, [32768, 0])

                # 3. 關閉 UI 提示音 -> 計時器響鈴執行緒仍正常發聲
                rec_buzzer.freqs.clear()
                rec_buzzer.duties.clear()
                m.station_state["ringing_type"] = "TIMER"
                m.ring_buzzer_worker("TIMER")
                self.assertEqual(rec_buzzer.freqs, [1500])
                self.assertEqual(rec_buzzer.duties, [32768, 0])

                # 4. 開啟 UI 提示音 -> 日常提示音恢復正常發聲
                rec_buzzer.freqs.clear()
                rec_buzzer.duties.clear()
                m.BUZZER_UI_BEEP = True
                m.play_tone(1800, 0.06)
                self.assertEqual(rec_buzzer.freqs, [1800])
                self.assertEqual(rec_buzzer.duties, [32768, 0])
        finally:
            self._tone_patcher.start()


    # -------------------- 14. [Sherpa] 本地 KWS 喚醒詞與防誤觸護欄 --------------------
    def test_sherpa_kws_daemon_trigger_and_guards(self):
        """kws_daemon：命中「老法師」應清緩衝並觸發 handle_voice_command；播報或等待指令時應略過"""
        m = self.mod
        fake_sherpa = mock.MagicMock()
        fake_sherpa.init_kws.return_value = True

        while not m._kws_audio_q.empty():
            m._kws_audio_q.get_nowait()

        def _fake_feed(chunk):
            m.station_state["running"] = False
            return "老法師"

        fake_sherpa.feed_kws_16k.side_effect = _fake_feed

        m.station_state["speaking"] = False
        m.station_state["recognizing_wake"] = False
        m.station_state["ai_busy"] = False
        m.station_state["waiting_command"] = False
        m.station_state["voice_cmd_chunks"] = [np.zeros(10, dtype=np.float32)]
        m._kws_audio_q.put(np.full(682, 0.02, dtype=np.float32))

        with mock.patch.object(m, "HAS_SHERPA_VOICE", True), \
             mock.patch.object(m, "USE_SHERPA_KWS", True), \
             mock.patch.object(m, "sherpa_voice", fake_sherpa), \
             mock.patch.object(m, "handle_voice_command") as mock_handle:
            m.kws_daemon()

        fake_sherpa.feed_kws_16k.assert_called_once()
        mock_handle.assert_called_once_with("老法師")
        self.assertEqual(m.station_state["voice_cmd_chunks"], [])
        self.assertEqual(m.station_state["last_heard"], "「老法師」")

        fake_sherpa.feed_kws_16k.reset_mock()
        m.station_state["running"] = True
        m.station_state["speaking"] = True
        m._kws_audio_q.put(np.full(682, 0.02, dtype=np.float32))

        orig_get = m._kws_audio_q.get
        calls = {"n": 0}

        def _get_once(timeout=0.5):
            calls["n"] += 1
            if calls["n"] == 1:
                return orig_get(timeout=0.1)
            m.station_state["running"] = False
            raise m.queue.Empty()

        with mock.patch.object(m, "HAS_SHERPA_VOICE", True), \
             mock.patch.object(m, "USE_SHERPA_KWS", True), \
             mock.patch.object(m, "sherpa_voice", fake_sherpa), \
             mock.patch.object(m._kws_audio_q, "get", side_effect=_get_once):
            m.kws_daemon()

        fake_sherpa.feed_kws_16k.assert_not_called()

    # -------------------- 15. [Sherpa] SenseVoice 離線辨識主路徑與斷網備援 --------------------
    def test_sherpa_sensevoice_stt_primary_and_fallback(self):
        """STT_ENGINE=sherpa 直接走 SenseVoice；STT_ENGINE=auto 斷網時優先由 SenseVoice 接手"""
        m = self.mod
        audio_48k = np.full(4800, 0.05, dtype=np.float32)
        fake_sherpa = mock.MagicMock()
        fake_sherpa.transcribe_sensevoice.return_value = "老法師 系統狀態"

        sync_thread = lambda target, **kw: mock.MagicMock(start=target)

        m.station_state["recognizing_wake"] = False
        m.station_state["ai_busy"] = False
        with mock.patch.object(m, "STT_ENGINE", "sherpa"), \
             mock.patch.object(m, "HAS_SHERPA_VOICE", True), \
             mock.patch.object(m, "sherpa_voice", fake_sherpa), \
             mock.patch.object(m.threading, "Thread", side_effect=sync_thread), \
             mock.patch.object(m, "handle_voice_command") as mock_handle, \
             mock.patch.object(m, "_transcribe_offline_whisper") as mock_whisper:
            m.verify_voice_async(audio_48k, is_manual_test=True)

        fake_sherpa.transcribe_sensevoice.assert_called_once()
        mock_whisper.assert_not_called()
        mock_handle.assert_called_once_with("老法師 系統狀態")

        fake_sherpa.transcribe_sensevoice.reset_mock()
        fake_sherpa.transcribe_sensevoice.return_value = "老法師 現在幾點"
        m.station_state["net_ok"] = False
        m.station_state["recognizing_wake"] = False
        m.station_state["ai_busy"] = False
        with mock.patch.object(m, "STT_ENGINE", "auto"), \
             mock.patch.object(m, "HAS_SHERPA_VOICE", True), \
             mock.patch.object(m, "sherpa_voice", fake_sherpa), \
             mock.patch.object(m.threading, "Thread", side_effect=sync_thread), \
             mock.patch.object(m, "handle_voice_command") as mock_handle, \
             mock.patch.object(m, "_transcribe_offline_whisper") as mock_whisper:
            m.verify_voice_async(audio_48k, is_manual_test=True)

        fake_sherpa.transcribe_sensevoice.assert_called_once()
        mock_whisper.assert_not_called()
        mock_handle.assert_called_once_with("老法師 現在幾點")


    # -------------------- 16. [TFT] 智慧圖文簡報頁主題分類與換行 --------------------
    def test_info_card_classify_and_wrap(self):
        """INFO_CARD：應依內容自動分類主題並將長文正確換行於 9 行內"""
        m = self.mod
        self.assertEqual(m._classify_info_card("台北內湖目前有雨，氣溫 16.6 度")[0], "WEATHER")
        self.assertEqual(m._classify_info_card("國道三號北上目前車流順暢")[0], "TRAFFIC")
        self.assertEqual(m._classify_info_card("台積電今日股價上漲 2%")[0], "FINANCE")
        self.assertEqual(m._classify_info_card("已設定五分鐘的計時器")[0], "SYSTEM")
        self.assertEqual(m._classify_info_card("樹莓派 5 採用四核心處理器")[0], "AI")

        lines = m._wrap_text_for_tft("這是一段用來測試螢幕自動換行功能的繁體中文長句子" * 3, font=None, max_width=140, max_lines=5)
        self.assertGreater(len(lines), 1)
        self.assertLessEqual(len(lines), 5)


    # -------------------- 17. [Cache] 智慧型時效記憶 (Smart TTL Cache) --------------------
    def test_smart_ttl_cache_policy_and_expiry(self):
        """智慧記憶應依類別配發不同 TTL（天氣 1 小時、股票 2 分鐘、時間不記憶）並支援正規化命中"""
        m = self.mod
        with m.smart_cache_lock:
            m.smart_answer_cache.clear()

        self.assertEqual(m._get_query_ttl("澳洲雪梨天氣")[0], 3600)
        self.assertEqual(m._get_query_ttl("台積電股價")[0], 120)
        self.assertEqual(m._get_query_ttl("國道三號路況")[0], 300)
        self.assertEqual(m._get_query_ttl("現在幾點")[0], 0)

        m._smart_cache_put("請問澳洲雪梨天氣？", "雪梨今天 19 度。")
        self.assertEqual(m._smart_cache_get("幫我查一下澳洲雪梨天氣"), "雪梨今天 19 度。")

        # 即時狀態不應寫入快取
        m._smart_cache_put("現在幾點", "下午五點。")
        self.assertIsNone(m._smart_cache_get("現在幾點"))


    # -------------------- 18. [Host] 主機遙測與室內感測器直接注入 + 阻斷外搜 --------------------
    def test_host_telemetry_prompt_and_local_guard(self):
        """主機與室內感測器數值應直接注入 System Prompt，且相關提問絕不觸發 SearXNG 外搜"""
        m = self.mod
        m.station_state["cpu_temp"] = 52.3
        m.station_state["mem_pct"] = 41.0
        m.station_state["mem_used_gb"] = 3.2
        m.station_state["mem_total_gb"] = 8.0
        m.station_state["disk_pct"] = 35.0
        m.station_state["uptime_str"] = "3小時15分"
        m.station_state["ip_addr"] = "192.168.1.50"
        m.station_state["indoor_temp"] = 24.5
        m.station_state["indoor_hum"] = 58.0

        sp = m._build_ollama_system_prompt()
        self.assertIn("室內感測器 溫度24.5度 濕度58.0%", sp)
        self.assertIn("CPU 52.3度", sp)
        self.assertIn("記憶體41%", sp)
        self.assertIn("192.168.1.50", sp)

        msgs = [{"role": "user", "content": "室內現在幾度？"}]
        _, hit = m._try_fast_searxng_enrich(msgs, "室內現在幾度？")
        self.assertFalse(hit)
        _, hit2 = m._try_fast_searxng_enrich(msgs, "樹莓派主機記憶體用了多少？")
        self.assertFalse(hit2)
        self.assertEqual(m._get_query_ttl("室內溫度幾度")[0], 0)


    # -------------------- 19. [Memory] 長期記憶、語音糾錯與個人知識庫 RAG --------------------
    def test_memory_engine_and_knowledge_rag(self):
        """memory_engine 應支援個人記憶、糾錯優先命中與 knowledge/ 文件檢索"""
        import tempfile
        import memory_engine as me

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(me, "DB_PATH", os.path.join(tmp, "mem.db")), \
                 mock.patch.object(me, "KNOWLEDGE_DIR", os.path.join(tmp, "kb")):
                os.makedirs(me.KNOWLEDGE_DIR, exist_ok=True)
                with open(os.path.join(me.KNOWLEDGE_DIR, "pins.md"), "w", encoding="utf-8") as f:
                    f.write("被動蜂鳴器接在 GPIO 13，綠燈接在 GPIO 6。")

                me.init_db()
                f_cnt, c_cnt = me.reindex_knowledge()
                self.assertEqual(f_cnt, 1)
                self.assertGreaterEqual(c_cnt, 1)

                me.add_memory("劉老師喜歡喝無糖烏龍茶")
                ctx = me.build_context_snippet("劉老師喜歡喝什麼茶")
                self.assertIn("無糖烏龍茶", ctx)

                kb_ctx = me.build_context_snippet("蜂鳴器接在哪個 GPIO")
                self.assertIn("GPIO 13", kb_ctx)

                me.add_correction("我的測試暗號是什麼", "暗號是老法師一號")
                self.assertEqual(me.find_correction("請問我的測試暗號是什麼？"), "暗號是老法師一號")


    # -------------------- 20. [Emotion] 動態向量情緒表情整合與自動切回 DASHBOARD --------------------
    def test_emotion_display_integration_and_auto_revert(self):
        """命中情緒時應以 EMOTION 取代 INFO_CARD 並維持 6.5~14s，渲染動態幀且逾時且非播報時切回 DASHBOARD"""
        m = self.mod
        self.assertTrue(m.HAS_EMOTION_DISPLAY)
        self.assertIn("emotion", m.station_state)
        self.assertIn("emotion_until", m.station_state)

        # 1. 命中情緒 -> 進入 EMOTION，維持時間在 6.5~14.0 秒之間
        t_before = time.time()
        disp_mode, emo = m._apply_reply_display("謝謝劉老師誇獎，我會繼續努力的！", user_text="你好棒喔")
        self.assertEqual(disp_mode, "EMOTION")
        self.assertEqual(emo, "HAPPY")
        self.assertEqual(m.station_state["mode"], "EMOTION")
        self.assertEqual(m.station_state["emotion"], "HAPPY")
        hold = m.station_state["emotion_until"] - t_before
        self.assertGreaterEqual(hold, 6.4)
        self.assertLessEqual(hold, 14.5)

        # 超長回覆維持時間應上限於 14 秒
        self.assertAlmostEqual(m._calc_emotion_hold_sec("長" * 200), 14.0, places=2)
        self.assertAlmostEqual(m._calc_emotion_hold_sec("短"), 6.5, places=2)

        # 2. 無情緒語句 -> 維持原本 INFO_CARD 文字呈現
        disp_mode2, emo2 = m._apply_reply_display("樹莓派 5 採用四核心處理器，效能大幅提升。", user_text="介紹樹莓派 5")
        self.assertEqual(disp_mode2, "INFO_CARD")
        self.assertIsNone(emo2)
        self.assertEqual(m.station_state["mode"], "INFO_CARD")
        self.assertIsNone(m.station_state["emotion"])

        # 3. ST7789 渲染：mode == 'EMOTION' 呼叫 render_emotion_frame(emo, width, height, phase=...)
        fake_disp = mock.MagicMock()
        fake_disp.width = 240
        fake_disp.height = 320
        fake_frame = object()
        fake_fonts = (mock.MagicMock(), mock.MagicMock(), mock.MagicMock())

        m.station_state["mode"] = "EMOTION"
        m.station_state["emotion"] = "LOVE"
        m.station_state["emotion_until"] = time.time() + 10.0
        m.station_state["speaking"] = False
        with mock.patch.object(m.emotion_display, "render_emotion_frame", return_value=fake_frame) as mock_render:
            m.render_tft_screen(fake_disp, fake_fonts)
        mock_render.assert_called_once()
        args, kwargs = mock_render.call_args
        self.assertEqual(args[:3], ("LOVE", 240, 320))
        self.assertIn("phase", kwargs)
        fake_disp.image.assert_called_once_with(fake_frame)

        # 4. 超過 emotion_until 但仍在 speaking 狀態 -> 維持 EMOTION 不提早切回
        fake_disp.image.reset_mock()
        m.station_state["emotion_until"] = time.time() - 1.0
        m.station_state["speaking"] = True
        with mock.patch.object(m.emotion_display, "render_emotion_frame", return_value=fake_frame) as mock_render:
            m.render_tft_screen(fake_disp, fake_fonts)
        mock_render.assert_called_once()
        self.assertEqual(m.station_state["mode"], "EMOTION")

        # 5. 超過 emotion_until 且不在 speaking 狀態 -> 自動切回 DASHBOARD
        fake_disp.image.reset_mock()
        m.station_state["speaking"] = False
        with mock.patch.object(m.emotion_display, "render_emotion_frame") as mock_render, \
             mock.patch.object(m, "Image", mock.MagicMock()), \
             mock.patch.object(m, "ImageDraw", mock.MagicMock()):
            m.render_tft_screen(fake_disp, fake_fonts)
        mock_render.assert_not_called()
        fake_disp.image.assert_called_once()
        self.assertEqual(m.station_state["mode"], "DASHBOARD")
        self.assertIsNone(m.station_state["emotion"])
        self.assertEqual(m.station_state["emotion_until"], 0.0)

    # -------------------- 21. [Emotion] 休眠喚醒 WELCOME 三階段動態動畫 --------------------
    def test_welcome_wake_animation_flow_and_auto_revert(self):
        """人臉辨識入座喚醒時應切入 WELCOME EMOTION (4.5s)、維持語音播報、從第 0 秒渲染並播完切回 DASHBOARD"""
        m = self.mod
        self.assertIn("emotion_start_ts", m.station_state)

        t_before = time.time()
        m.handle_voice_command("我剛入座")
        t_after = time.time()

        self.assertEqual(m.station_state["mode"], "EMOTION")
        self.assertEqual(m.station_state["emotion"], "WELCOME")
        self.assertGreaterEqual(m.station_state["emotion_start_ts"], t_before)
        self.assertLessEqual(m.station_state["emotion_start_ts"], t_after)
        self.assertAlmostEqual(
            m.station_state["emotion_until"] - m.station_state["emotion_start_ts"],
            4.5,
            places=2,
        )
        self.assertEqual(self.spoken[-1], "歡迎回來，系統已就緒。")

        # 驗證 speak_async(preserve_display=True) 實際執行時不會覆寫 WELCOME 畫面為 INFO_CARD 或 DASHBOARD
        self._speak_patcher.stop()
        try:
            sync_thread = lambda target, **kw: mock.MagicMock(start=target)
            with mock.patch.object(m.threading, "Thread", side_effect=sync_thread), \
                 mock.patch.object(m, "HAS_TTS_ENGINE", False), \
                 mock.patch.object(m, "synthesize_tts_to_memory", return_value=None), \
                 mock.patch.object(m.time, "sleep"):
                m.speak_async("歡迎回來，系統已就緒。", preserve_display=True)
            self.assertEqual(m.station_state["mode"], "EMOTION")
            self.assertEqual(m.station_state["emotion"], "WELCOME")
            self.assertFalse(m.station_state["speaking"])
        finally:
            self._speak_patcher.start()

        # ST7789 渲染 WELCOME 時應傳入 phase = time.time() - emotion_start_ts（從第 0 秒開始）
        fake_disp = mock.MagicMock()
        fake_disp.width = 240
        fake_disp.height = 320
        fake_frame = object()
        fake_fonts = (mock.MagicMock(), mock.MagicMock(), mock.MagicMock())

        start_ts = time.time() - 0.35
        m.station_state["emotion_start_ts"] = start_ts
        m.station_state["emotion_until"] = start_ts + 4.5
        m.station_state["speaking"] = False
        with mock.patch.object(m.emotion_display, "render_emotion_frame", return_value=fake_frame) as mock_render:
            m.render_tft_screen(fake_disp, fake_fonts)
        mock_render.assert_called_once()
        args, kwargs = mock_render.call_args
        self.assertEqual(args[:3], ("WELCOME", 240, 320))
        self.assertIn("phase", kwargs)
        self.assertGreaterEqual(kwargs["phase"], 0.3)
        self.assertLess(kwargs["phase"], 1.5)
        fake_disp.image.assert_called_once_with(fake_frame)

        # 播放滿 4.5 秒且非播報中 -> 自動切回 DASHBOARD
        fake_disp.image.reset_mock()
        m.station_state["emotion_until"] = time.time() - 0.1
        with mock.patch.object(m.emotion_display, "render_emotion_frame") as mock_render, \
             mock.patch.object(m, "Image", mock.MagicMock()), \
             mock.patch.object(m, "ImageDraw", mock.MagicMock()):
            m.render_tft_screen(fake_disp, fake_fonts)
        mock_render.assert_not_called()
        fake_disp.image.assert_called_once()
        self.assertEqual(m.station_state["mode"], "DASHBOARD")
        self.assertIsNone(m.station_state["emotion"])
        self.assertEqual(m.station_state["emotion_start_ts"], 0.0)
        self.assertEqual(m.station_state["emotion_until"], 0.0)

    # -------------------- 22. [Emotion] 休眠前 2 秒 SLEEPY 過場動畫、單次觸發與中斷喚醒 --------------------
    def test_sleepy_pre_sleep_animation_interrupt_and_once_guard(self):
        """進入螢幕休眠前應以 ~12 FPS 播放 2.0s SLEEPY 過場再關背光；已休眠不重播；互動喚醒立即中止並維持亮屏"""
        m = self.mod

        class _FakeBacklight:
            def __init__(self, initial=True):
                self.value = initial

        fake_bl = _FakeBacklight(initial=True)
        fake_disp = mock.MagicMock()
        fake_disp.width = 240
        fake_disp.height = 320

        # 1. 從亮屏轉入休眠：完整播放 0.0 -> 2.0 秒 SLEEPY (~12 FPS)，結束後關閉背光
        m.station_state["screen_on"] = True
        m.station_state["mode"] = "SPIDER"
        m.station_state["face_locked"] = False
        m.station_state["speaking"] = False
        m.station_state["ai_busy"] = False
        m.station_state["waiting_command"] = False
        m.station_state["ringing_type"] = None
        m.station_state["last_seen_ts"] = time.time() - 500.0

        rendered_phases = []

        def _fake_render(emo, width, height, phase=None):
            self.assertEqual((emo, width, height), ("SLEEPY", 240, 320))
            self.assertTrue(fake_bl.value)
            rendered_phases.append(phase)
            return f"frame-{len(rendered_phases)}"

        with mock.patch.object(m, "backlight", fake_bl), \
             mock.patch.object(m.emotion_display, "render_emotion_frame", side_effect=_fake_render) as mock_render, \
             mock.patch.object(m.time, "sleep"):
            slept = m.enter_screen_sleep(fake_disp)

        self.assertTrue(slept)
        self.assertFalse(m.station_state["screen_on"])
        self.assertFalse(fake_bl.value)
        self.assertGreaterEqual(len(rendered_phases), 20)
        self.assertAlmostEqual(rendered_phases[0], 0.0, places=3)
        self.assertAlmostEqual(rendered_phases[-1], 2.0, places=3)
        self.assertEqual(rendered_phases, sorted(rendered_phases))
        self.assertEqual(fake_disp.image.call_count, len(rendered_phases))

        # 2. 已休眠狀態下再次呼叫：不得重複播放 SLEEPY 動畫
        fake_disp.image.reset_mock()
        with mock.patch.object(m, "backlight", fake_bl), \
             mock.patch.object(m.emotion_display, "render_emotion_frame") as mock_render, \
             mock.patch.object(m.time, "sleep"):
            slept_again = m.enter_screen_sleep(fake_disp)

        self.assertFalse(slept_again)
        mock_render.assert_not_called()
        fake_disp.image.assert_not_called()
        self.assertFalse(m.station_state["screen_on"])
        self.assertFalse(fake_bl.value)

        # 3. 播放中途出現各類互動喚醒 -> 立即中止休眠流程並保持亮屏
        wake_triggers = [
            ("speaking", lambda: m.station_state.__setitem__("speaking", True)),
            ("ai_busy", lambda: m.station_state.__setitem__("ai_busy", True)),
            ("waiting_command", lambda: m.station_state.__setitem__("waiting_command", True)),
            ("last_seen_ts", lambda: m.station_state.__setitem__("last_seen_ts", time.time())),
        ]
        for label, trigger_fn in wake_triggers:
            with self.subTest(trigger=label):
                fake_bl = _FakeBacklight(initial=True)
                fake_disp.image.reset_mock()
                m.station_state["screen_on"] = True
                m.station_state["mode"] = "SPIDER"
                m.station_state["face_locked"] = False
                m.station_state["speaking"] = False
                m.station_state["ai_busy"] = False
                m.station_state["waiting_command"] = False
                m.station_state["ringing_type"] = None
                m.station_state["last_seen_ts"] = time.time() - 500.0

                call_cnt = {"n": 0}

                def _interrupt_render(emo, width, height, phase=None):
                    call_cnt["n"] += 1
                    if call_cnt["n"] == 4:
                        trigger_fn()
                    return object()

                with mock.patch.object(m, "backlight", fake_bl), \
                     mock.patch.object(m.emotion_display, "render_emotion_frame", side_effect=_interrupt_render), \
                     mock.patch.object(m.time, "sleep"):
                    slept_res = m.enter_screen_sleep(fake_disp)

                self.assertFalse(slept_res)
                self.assertEqual(call_cnt["n"], 4)
                self.assertTrue(m.station_state["screen_on"])
                self.assertTrue(fake_bl.value)
                self.assertEqual(m.station_state["mode"], "DASHBOARD")

    # -------------------- 23. [Telegram] 音樂面板 InlineKeyboard 與兩段式安全刪歌 --------------------
    def test_tg_music_inline_keyboard_contains_delete_button(self):
        """Telegram 音樂控制面板應回傳 InlineKeyboard，並包含「🗑️ 刪除目前歌曲」(music_del_ask) 按鈕"""
        m = self.mod
        posted = []

        def _fake_post(url, json=None, timeout=None):
            posted.append((url, json))
            return mock.MagicMock(ok=True, status_code=200, text="ok")

        with mock.patch.object(m._tg_session, "post", side_effect=_fake_post):
            m.send_tg_message("999999", "🎵 音樂控制面板", "music")

        self.assertEqual(len(posted), 1)
        url, payload = posted[0]
        self.assertTrue(url.endswith("/sendMessage"))
        self.assertIn("reply_markup", payload)
        self.assertIn("inline_keyboard", payload["reply_markup"])
        buttons = [btn for row in payload["reply_markup"]["inline_keyboard"] for btn in row]
        self.assertIn({"text": "🗑️ 刪除目前歌曲", "callback_data": "music_del_ask"}, buttons)

    def test_tg_music_delete_ask_and_cancel_flow(self):
        """兩段式刪歌：未授權攔截、未播保護、詢問顯示檔名與確認/取消按鈕、點擊取消不刪檔並更新訊息"""
        m = self.mod
        posted = []

        def _fake_post(url, json=None, timeout=None):
            posted.append((url, json))
            return mock.MagicMock(ok=True, status_code=200, text="ok")

        with tempfile.TemporaryDirectory() as tmp_root:
            mp3_dir = Path(tmp_root) / "mp3"
            mp3_dir.mkdir(parents=True, exist_ok=True)
            song_a = mp3_dir / "dislike_song.mp3"
            song_a.write_bytes(b"fake-mp3-data")

            with mock.patch.object(m, "BASE_DIR", tmp_root), \
                 mock.patch.object(m._tg_session, "post", side_effect=_fake_post):
                # 1. 未授權 Chat ID 應攔截
                ok_unauth = m.handle_tg_callback_query({
                    "id": "cb_unauth",
                    "data": "music_del_ask",
                    "message": {"message_id": 10, "chat": {"id": 123456}},
                })
                self.assertFalse(ok_unauth)
                self.assertTrue(posted[-1][0].endswith("/answerCallbackQuery"))
                self.assertTrue(posted[-1][1].get("show_alert"))

                # 2. 目前沒有正在播放歌曲時點擊 music_del_ask -> 不傳送確認刪除按鈕
                posted.clear()
                ok_idle = m.handle_tg_callback_query({
                    "id": "cb_idle",
                    "data": "music_del_ask",
                    "message": {"message_id": 11, "chat": {"id": 999999}},
                })
                self.assertTrue(ok_idle)
                self.assertIsNone(m.music_state["pending_delete_song"])
                send_calls = [p for u, p in posted if u.endswith("/sendMessage")]
                self.assertEqual(len(send_calls), 1)
                self.assertIn("沒有正在播放", send_calls[0]["text"])

                # 3. 播放中點擊 music_del_ask -> 顯示檔名與確認/取消兩個 Inline 按鈕
                posted.clear()
                fake_thread = mock.MagicMock()
                fake_thread.is_alive.return_value = True
                m.music_state["thread"] = fake_thread
                m.music_state["stop_event"].clear()
                m.music_state["current_song"] = str(song_a)
                m.music_state["playlist"] = [str(song_a)]
                m.music_state["idx"] = 1

                ok_ask = m.handle_tg_callback_query({
                    "id": "cb_ask",
                    "data": "music_del_ask",
                    "message": {"message_id": 12, "chat": {"id": 999999}},
                })
                self.assertTrue(ok_ask)
                self.assertEqual(m.music_state["pending_delete_song"], str(song_a))
                send_calls = [p for u, p in posted if u.endswith("/sendMessage")]
                self.assertEqual(len(send_calls), 1)
                self.assertIn("dislike_song.mp3", send_calls[0]["text"])
                kb_btns = [
                    btn
                    for row in send_calls[0]["reply_markup"]["inline_keyboard"]
                    for btn in row
                ]
                self.assertEqual(
                    kb_btns,
                    [
                        {"text": "✅ 確認永久刪除", "callback_data": "music_del_confirm"},
                        {"text": "❌ 取消", "callback_data": "music_del_cancel"},
                    ],
                )

                # 4. 點擊 music_del_cancel -> 更新訊息為「已取消刪除操作」且實體檔未被刪除
                posted.clear()
                ok_cancel = m.handle_tg_callback_query({
                    "id": "cb_cancel",
                    "data": "music_del_cancel",
                    "message": {"message_id": 99, "chat": {"id": 999999}},
                })
                self.assertTrue(ok_cancel)
                self.assertIsNone(m.music_state["pending_delete_song"])
                self.assertTrue(song_a.exists())
                edit_calls = [p for u, p in posted if u.endswith("/editMessageText")]
                self.assertEqual(len(edit_calls), 1)
                self.assertEqual(edit_calls[0]["message_id"], 99)
                self.assertEqual(edit_calls[0]["text"], "已取消刪除操作")

    def test_tg_music_delete_confirm_deletes_updates_playlist_and_autoplays_next(self):
        """點擊 music_del_confirm：先停止播放釋放檔案、刪除暫存 mp3、更新播放清單、有剩餘歌自動播下一首並更新確認訊息"""
        m = self.mod
        posted = []

        def _fake_post(url, json=None, timeout=None):
            posted.append((url, json))
            return mock.MagicMock(ok=True, status_code=200, text="ok")

        with tempfile.TemporaryDirectory() as tmp_root:
            mp3_dir = Path(tmp_root) / "mp3"
            mp3_dir.mkdir(parents=True, exist_ok=True)
            song_1 = mp3_dir / "bad_track.mp3"
            song_2 = mp3_dir / "good_track.mp3"
            song_1.write_bytes(b"bad-audio")
            song_2.write_bytes(b"good-audio")

            fake_thread = mock.MagicMock()
            fake_thread.is_alive.return_value = True
            fake_proc = mock.MagicMock()

            m.music_state["thread"] = fake_thread
            m.music_state["proc"] = fake_proc
            m.music_state["stop_event"].clear()
            m.music_state["current_song"] = str(song_1)
            m.music_state["playlist"] = [str(song_1), str(song_2)]
            m.music_state["idx"] = 1

            with mock.patch.object(m, "BASE_DIR", tmp_root), \
                 mock.patch.object(m._tg_session, "post", side_effect=_fake_post), \
                 mock.patch.object(m, "play_music_cmd", return_value=(True, "為您隨機播放音樂。")) as mock_play:
                # 階段一：點擊詢問
                self.assertTrue(m.handle_tg_callback_query({
                    "id": "cb_ask_1",
                    "data": "music_del_ask",
                    "message": {"message_id": 20, "chat": {"id": 999999}},
                }))
                # 階段二：確認永久刪除
                posted.clear()
                self.assertTrue(m.handle_tg_callback_query({
                    "id": "cb_confirm_1",
                    "data": "music_del_confirm",
                    "message": {"message_id": 21, "chat": {"id": 999999}},
                }))

                # 確認先停止播放釋放程序與執行緒
                self.assertTrue(m.music_state["stop_event"].is_set())
                fake_proc.kill.assert_called()
                fake_proc.wait.assert_called()
                fake_thread.join.assert_called()

                # 確認僅刪除目標檔案並保留其他歌曲、更新播放清單、自動播放下一首
                self.assertFalse(song_1.exists())
                self.assertTrue(song_2.exists())
                self.assertEqual(m.music_state["playlist"], [str(song_2)])
                self.assertEqual(m.music_state["idx"], 0)
                self.assertIsNone(m.music_state["current_song"])
                mock_play.assert_called_once()

                edit_calls = [p for u, p in posted if u.endswith("/editMessageText")]
                self.assertEqual(len(edit_calls), 1)
                self.assertEqual(edit_calls[0]["message_id"], 21)
                self.assertIn("bad_track.mp3", edit_calls[0]["text"])
                self.assertIn("自動播放下一首", edit_calls[0]["text"])

                # 刪除最後一首歌 -> 不應觸發 play_music_cmd，並回報已無其他歌曲
                mock_play.reset_mock()
                posted.clear()
                m.music_state["thread"] = fake_thread
                m.music_state["proc"] = fake_proc
                m.music_state["stop_event"].clear()
                m.music_state["current_song"] = str(song_2)
                m.music_state["playlist"] = [str(song_2)]
                m.music_state["idx"] = 1

                self.assertTrue(m.handle_tg_callback_query({
                    "id": "cb_ask_2",
                    "data": "music_del_ask",
                    "message": {"message_id": 22, "chat": {"id": 999999}},
                }))
                posted.clear()
                self.assertTrue(m.handle_tg_callback_query({
                    "id": "cb_confirm_2",
                    "data": "music_del_confirm",
                    "message": {"message_id": 23, "chat": {"id": 999999}},
                }))

                self.assertFalse(song_2.exists())
                self.assertEqual(m.music_state["playlist"], [])
                mock_play.assert_not_called()
                edit_calls2 = [p for u, p in posted if u.endswith("/editMessageText")]
                self.assertEqual(len(edit_calls2), 1)
                self.assertIn("good_track.mp3", edit_calls2[0]["text"])
                self.assertIn("已無其他歌曲", edit_calls2[0]["text"])

    def test_tg_music_delete_path_security_guards(self):
        """路徑防護：拒絕刪除 mp3 目錄外檔案、../ 路徑穿越、同前綴目錄、非 .mp3 檔與符號連結"""
        m = self.mod
        posted = []

        def _fake_post(url, json=None, timeout=None):
            posted.append((url, json))
            return mock.MagicMock(ok=True, status_code=200, text="ok")

        with tempfile.TemporaryDirectory() as tmp_root:
            root = Path(tmp_root)
            mp3_dir = root / "mp3"
            mp3_dir.mkdir(parents=True, exist_ok=True)
            sibling_dir = root / "mp3_evil"
            sibling_dir.mkdir(parents=True, exist_ok=True)

            outside_mp3 = root / "outside.mp3"
            outside_mp3.write_bytes(b"keep-outside")
            sibling_mp3 = sibling_dir / "trick.mp3"
            sibling_mp3.write_bytes(b"keep-sibling")
            non_mp3_inside = mp3_dir / "important.txt"
            non_mp3_inside.write_text("keep-txt", encoding="utf-8")
            fake_dir_mp3 = mp3_dir / "folder.mp3"
            fake_dir_mp3.mkdir()
            symlink_escape = mp3_dir / "escape.mp3"
            os.symlink(str(outside_mp3), str(symlink_escape))
            traversal_path = os.path.join(str(mp3_dir), "..", "outside.mp3")

            unsafe_cases = [
                ("outside_dir", str(outside_mp3)),
                ("path_traversal", traversal_path),
                ("sibling_prefix", str(sibling_mp3)),
                ("non_mp3_file", str(non_mp3_inside)),
                ("symlink_escape", str(symlink_escape)),
                ("directory_named_mp3", str(fake_dir_mp3)),
                ("mp3_dir_itself", str(mp3_dir)),
            ]

            with mock.patch.object(m, "BASE_DIR", tmp_root), \
                 mock.patch.object(m._tg_session, "post", side_effect=_fake_post), \
                 mock.patch.object(m, "play_music_cmd") as mock_play:
                for label, bad_path in unsafe_cases:
                    with self.subTest(case=label):
                        posted.clear()
                        m.music_state["pending_delete_song"] = bad_path
                        m.music_state["current_song"] = bad_path
                        self.assertTrue(m.handle_tg_callback_query({
                            "id": f"cb_{label}",
                            "data": "music_del_confirm",
                            "message": {"message_id": 50, "chat": {"id": 999999}},
                        }))
                        edit_calls = [p for u, p in posted if u.endswith("/editMessageText")]
                        self.assertEqual(len(edit_calls), 1)
                        self.assertIn("刪除遭拒", edit_calls[0]["text"])

                mock_play.assert_not_called()

            # 確認所有受保護檔案與目錄均完好無損
            self.assertTrue(outside_mp3.exists())
            self.assertTrue(sibling_mp3.exists())
            self.assertTrue(non_mp3_inside.exists())
            self.assertTrue(fake_dir_mp3.is_dir())
            self.assertTrue(os.path.islink(symlink_escape))

    # -------------------- 24. [語音刪歌] 12 秒二次確認防誤刪機制 --------------------
    def test_voice_music_delete_ask_and_cancel_keeps_file(self):
        """語音刪歌：未播保護、觸發詢問絕不刪檔並設定 12 秒期限；說取消／不要／算了／留著保留檔案"""
        m = self.mod
        self.assertIn("pending_delete_music_path", m.station_state)
        self.assertIn("pending_delete_music_until", m.station_state)

        # 1. 未播放歌曲時說「刪掉這首歌」-> 提示無法刪除，不進入待確認狀態
        self.assertTrue(m.try_execute_voice_control("刪掉這首歌"))
        self.assertIn("沒有播放中", self.spoken[-1])
        self.assertEqual(m.station_state["pending_delete_music_path"], "")
        self.assertEqual(m.station_state["pending_delete_music_until"], 0.0)

        with tempfile.TemporaryDirectory() as tmp_root:
            mp3_dir = Path(tmp_root) / "mp3"
            mp3_dir.mkdir(parents=True, exist_ok=True)
            song_a = mp3_dir / "RainyNight_FAV.mp3"
            song_a.write_bytes(b"fake-mp3-content")

            fake_thread = mock.MagicMock()
            fake_thread.is_alive.return_value = True
            fake_proc = mock.MagicMock()

            m.music_state["thread"] = fake_thread
            m.music_state["proc"] = fake_proc
            m.music_state["stop_event"].clear()
            m.music_state["current_song"] = str(song_a)
            m.music_state["playlist"] = [str(song_a)]
            m.music_state["idx"] = 1

            with mock.patch.object(m, "BASE_DIR", tmp_root):
                # 2. 四種觸發詞均只詢問並設 12 秒期限，絕不刪檔；各種取消詞皆保留檔案並清除狀態
                pairs = [
                    ("刪掉這首歌", "取消"),
                    ("刪除這首歌", "不要"),
                    ("刪掉這首", "算了"),
                    ("不喜歡這首歌", "留著"),
                    ("刪掉這首歌", "不要確認刪除"),
                ]
                for trigger_cmd, cancel_cmd in pairs:
                    with self.subTest(trigger=trigger_cmd, cancel=cancel_cmd):
                        t_before = time.time()
                        self.assertTrue(m.try_execute_voice_control(trigger_cmd))
                        t_after = time.time()

                        self.assertTrue(song_a.exists())
                        self.assertEqual(m.station_state["pending_delete_music_path"], str(song_a))
                        self.assertGreaterEqual(m.station_state["pending_delete_music_until"], t_before + 11.9)
                        self.assertLessEqual(m.station_state["pending_delete_music_until"], t_after + 12.1)
                        self.assertEqual(
                            self.spoken[-1],
                            "確定要永久刪除『RainyNight』嗎？請說確認刪除或取消。",
                        )

                        # 12 秒內說取消 -> 清除待確認狀態、播報已取消、實體檔保留
                        self.assertTrue(m.try_execute_voice_control(cancel_cmd))
                        self.assertEqual(m.station_state["pending_delete_music_path"], "")
                        self.assertEqual(m.station_state["pending_delete_music_until"], 0.0)
                        self.assertIn("已取消", self.spoken[-1])
                        self.assertTrue(song_a.exists())

    def test_voice_music_delete_confirm_deletes_and_autoplays_next(self):
        """語音刪歌：12 秒內說確認刪除／確定刪除／確認／確定／是的，清除狀態、刪除 mp3 檔並自動切歌"""
        m = self.mod
        confirm_phrases = ("確認刪除", "確定刪除", "確認", "確定", "是的")

        for idx, phrase in enumerate(confirm_phrases):
            with self.subTest(confirm_phrase=phrase), tempfile.TemporaryDirectory() as tmp_root:
                mp3_dir = Path(tmp_root) / "mp3"
                mp3_dir.mkdir(parents=True, exist_ok=True)
                song_1 = mp3_dir / f"target_{idx}.mp3"
                song_2 = mp3_dir / f"keep_{idx}.mp3"
                song_1.write_bytes(b"target-audio")
                song_2.write_bytes(b"keep-audio")

                fake_thread = mock.MagicMock()
                fake_thread.is_alive.return_value = True
                fake_proc = mock.MagicMock()

                m.music_state["thread"] = fake_thread
                m.music_state["proc"] = fake_proc
                m.music_state["stop_event"].clear()
                m.music_state["current_song"] = str(song_1)
                m.music_state["playlist"] = [str(song_1), str(song_2)]
                m.music_state["idx"] = 1

                with mock.patch.object(m, "BASE_DIR", tmp_root), \
                     mock.patch.object(m, "play_music_cmd", return_value=(True, "為您隨機播放音樂。")) as mock_play:
                    # 觸發詢問（此時絕不刪檔）
                    self.assertTrue(m.try_execute_voice_control("刪掉這首歌"))
                    self.assertTrue(song_1.exists())
                    self.assertEqual(m.station_state["pending_delete_music_path"], str(song_1))

                    # 12 秒內說確認詞 -> 真正刪檔並自動播下一首
                    self.assertTrue(m.try_execute_voice_control(phrase))
                    self.assertEqual(m.station_state["pending_delete_music_path"], "")
                    self.assertEqual(m.station_state["pending_delete_music_until"], 0.0)
                    self.assertFalse(song_1.exists())
                    self.assertTrue(song_2.exists())
                    mock_play.assert_called_once()
                    self.assertIn("已永久刪除歌曲", self.spoken[-1])
                    self.assertIn("自動播放下一首", self.spoken[-1])

    def test_voice_music_delete_timeout_clears_state_without_deleting(self):
        """語音刪歌：超過 12 秒後自動清除待確認狀態，說確認刪除不誤刪，且不影響正常指令與對話"""
        m = self.mod

        with tempfile.TemporaryDirectory() as tmp_root:
            mp3_dir = Path(tmp_root) / "mp3"
            mp3_dir.mkdir(parents=True, exist_ok=True)
            song_a = mp3_dir / "TimeoutSong.mp3"
            song_a.write_bytes(b"keep-after-timeout")

            fake_thread = mock.MagicMock()
            fake_thread.is_alive.return_value = True
            m.music_state["thread"] = fake_thread
            m.music_state["proc"] = mock.MagicMock()
            m.music_state["stop_event"].clear()
            m.music_state["current_song"] = str(song_a)
            m.music_state["playlist"] = [str(song_a)]
            m.music_state["idx"] = 1

            with mock.patch.object(m, "BASE_DIR", tmp_root):
                # 1. 觸發詢問
                self.assertTrue(m.try_execute_voice_control("刪掉這首歌"))
                self.assertTrue(song_a.exists())
                self.assertEqual(m.station_state["pending_delete_music_path"], str(song_a))

                # 2. 模擬超過 12 秒
                m.station_state["pending_delete_music_until"] = time.time() - 0.5

                # 3. 超過 12 秒後說「確認刪除」-> 不攔截、不刪檔、自動清除待確認狀態
                self.assertFalse(m.try_execute_voice_control("確認刪除"))
                self.assertTrue(song_a.exists())
                self.assertEqual(m.station_state["pending_delete_music_path"], "")
                self.assertEqual(m.station_state["pending_delete_music_until"], 0.0)

                # 4. 正常語音指令不受影響
                self.assertTrue(m.try_execute_voice_control("系統狀態"))
                self.assertIn("內湖目前", self.spoken[-1])

                # 5. 再次觸發詢問並超時，直接進入正常語音指令時也應自動清除待確認狀態
                self.assertTrue(m.try_execute_voice_control("不喜歡這首歌"))
                m.station_state["pending_delete_music_until"] = time.time() - 1.0
                self.assertTrue(m.try_execute_voice_control("現在幾點"))
                self.assertEqual(m.station_state["pending_delete_music_path"], "")
                self.assertEqual(m.station_state["pending_delete_music_until"], 0.0)
                self.assertTrue(song_a.exists())

    # -------------------- 25. [ImageViewer] 找圖語意解析、本地暫存圖讀取渲染與 IMAGE_VIEW 生命週期 --------------------
    def test_image_viewer_extract_request_parsing(self):
        """image_viewer.extract_image_request：正確區分 auto / local / web 來源並抽取純關鍵字"""
        m = self.mod
        self.assertTrue(m.HAS_IMAGE_VIEWER)
        self.assertIsNotNone(m.image_viewer)

        cases = [
            ("幫我找柴犬的圖片", ("auto", "柴犬")),
            ("水豚長什麼樣子？", ("auto", "水豚")),
            ("本地顯示貓咪照片", ("local", "貓咪")),
            ("上網搜尋玉山照片", ("web", "玉山")),
            ("網路找台北101圖片", ("web", "台北101")),
            ("今天台北天氣如何", ("", "")),
            ("拍張照", ("", "")),
            ("", ("", "")),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(m.image_viewer.extract_image_request(text), expected)

    def test_image_viewer_local_temp_image_dispatch_and_tft_render(self):
        """語音／文字找圖：讀取本地暫存圖渲染至 ST7789、進入 IMAGE_VIEW 18s，逾時且非播報時自動清除切回 DASHBOARD"""
        from PIL import Image as RealPILImage

        m = self.mod
        self.assertTrue(m.HAS_IMAGE_VIEWER)
        self.assertIn("image_frame", m.station_state)
        self.assertIn("image_until", m.station_state)
        self.assertIn("image_caption", m.station_state)

        fake_disp = mock.MagicMock()
        fake_disp.width = 240
        fake_disp.height = 320
        fake_fonts = (mock.MagicMock(), mock.MagicMock(), mock.MagicMock())

        with tempfile.TemporaryDirectory() as tmp_img_dir:
            sample_path = Path(tmp_img_dir) / "shiba_local.png"
            RealPILImage.new("RGB", (320, 180), (210, 120, 40)).save(sample_path)

            with mock.patch.object(m, "disp", fake_disp), \
                 mock.patch.object(m.image_viewer, "_LOCAL_IMAGE_DIRS", [Path(tmp_img_dir)]), \
                 mock.patch.object(m.image_viewer, "fetch_web_image", side_effect=AssertionError("不得觸發真實網路搜尋")), \
                 mock.patch.object(m, "_dispatch_ollama_cmd") as mock_ollama:
                # 1. 語音指令命中找圖需求 -> 不進入一般 Ollama 聊天，直接讀取本地圖並切換 IMAGE_VIEW
                t_before = time.time()
                m.handle_voice_command("老法師 本地顯示shiba_local照片")
                t_after = time.time()

                mock_ollama.assert_not_called()
                self.assertEqual(m.station_state["mode"], "IMAGE_VIEW")
                self.assertIsNotNone(m.station_state["image_frame"])
                self.assertEqual(m.station_state["image_frame"].size, (240, 320))
                self.assertEqual(m.station_state["image_frame"].mode, "RGB")
                self.assertGreaterEqual(m.station_state["image_until"], t_before + 17.8)
                self.assertLessEqual(m.station_state["image_until"], t_after + 18.2)
                self.assertIn("shiba_local", m.station_state["image_caption"])
                self.assertIn("已從", self.spoken[-1])
                self.assertIn("顯示", self.spoken[-1])

                # 2. ST7789 渲染：mode == 'IMAGE_VIEW' 直接呼叫 disp.image(image_frame) 並 sleep(0.25)
                frame_ref = m.station_state["image_frame"]
                m.station_state["speaking"] = False
                with mock.patch.object(m.time, "sleep") as mock_sleep:
                    m.render_tft_screen(fake_disp, fake_fonts)
                fake_disp.image.assert_called_once_with(frame_ref)
                mock_sleep.assert_called_once_with(0.25)
                self.assertEqual(m.station_state["mode"], "IMAGE_VIEW")

                # 3. 超過 image_until 但仍在 speaking 狀態 -> 維持 IMAGE_VIEW 不提早清除
                fake_disp.image.reset_mock()
                m.station_state["image_until"] = time.time() - 1.0
                m.station_state["speaking"] = True
                with mock.patch.object(m.time, "sleep") as mock_sleep:
                    m.render_tft_screen(fake_disp, fake_fonts)
                fake_disp.image.assert_called_once_with(frame_ref)
                mock_sleep.assert_called_once_with(0.25)
                self.assertEqual(m.station_state["mode"], "IMAGE_VIEW")
                self.assertIs(m.station_state["image_frame"], frame_ref)

                # 4. 超過 image_until 且不在 speaking 狀態 -> 自動清除 image_frame 並切回 DASHBOARD
                fake_disp.image.reset_mock()
                m.station_state["speaking"] = False
                with mock.patch.object(m, "Image", mock.MagicMock()), \
                     mock.patch.object(m, "ImageDraw", mock.MagicMock()), \
                     mock.patch.object(m.time, "sleep") as mock_sleep:
                    m.render_tft_screen(fake_disp, fake_fonts)
                mock_sleep.assert_not_called()
                fake_disp.image.assert_called_once()
                self.assertEqual(m.station_state["mode"], "DASHBOARD")
                self.assertIsNone(m.station_state["image_frame"])
                self.assertEqual(m.station_state["image_until"], 0.0)
                self.assertEqual(m.station_state["image_caption"], "")

                # 5. 文字（Telegram）找圖分派：同步回傳 TG 訊息；找無本地圖時回覆提示而不呼叫網路
                with mock.patch.object(m, "send_tg_message") as mock_tg:
                    self.assertTrue(m.try_handle_image_request("本地找shiba_local圖片", tg_chat_id="999999"))
                    self.assertEqual(m.station_state["mode"], "IMAGE_VIEW")
                    mock_tg.assert_called_once()
                    self.assertIn("shiba_local", mock_tg.call_args.args[1])

                    mock_tg.reset_mock()
                    self.assertTrue(m.try_handle_image_request("本地找不存在的恐龍照片", tg_chat_id="999999"))
                    self.assertIn("找不到", self.spoken[-1])
                    mock_tg.assert_called_once()
                    self.assertIn("找不到", mock_tg.call_args.args[1])

    def test_image_viewer_render_image_bytes(self):
        """image_viewer.render_image_bytes：支援 JPEG/RGBA PNG 二進位資料等比例渲染，異常資料安全回傳 None"""
        import io
        from PIL import Image as RealPILImage

        m = self.mod
        self.assertTrue(m.HAS_IMAGE_VIEWER)

        # 1. 合法 JPEG（橫向 320x160）-> 轉成 240x320 RGB 畫面
        jpg_buf = io.BytesIO()
        RealPILImage.new("RGB", (320, 160), (180, 90, 40)).save(jpg_buf, format="JPEG")
        out_jpg = m.image_viewer.render_image_bytes(jpg_buf.getvalue(), 240, 320)
        self.assertIsNotNone(out_jpg)
        self.assertEqual(out_jpg.mode, "RGB")
        self.assertEqual(out_jpg.size, (240, 320))
        # 中心點應呈現原圖色系，而非全黑背景
        r, g, b = out_jpg.getpixel((120, 160))
        self.assertGreater(r, 120)

        # 2. 合法 RGBA PNG（直向 120x300）自訂尺寸 -> 轉成 160x120 RGB 畫面
        png_buf = io.BytesIO()
        RealPILImage.new("RGBA", (120, 300), (40, 160, 220, 180)).save(png_buf, format="PNG")
        out_png = m.image_viewer.render_image_bytes(png_buf.getvalue(), 160, 120)
        self.assertIsNotNone(out_png)
        self.assertEqual(out_png.mode, "RGB")
        self.assertEqual(out_png.size, (160, 120))

        # 3. 損毀或空白二進位資料 -> 不拋例外，回傳 None
        self.assertIsNone(m.image_viewer.render_image_bytes(b"not-a-valid-image", 240, 320))
        self.assertIsNone(m.image_viewer.render_image_bytes(b"", 240, 320))

    def test_image_viewer_clean_query_and_wiki_fallback_integration(self):
        """找圖整合流程：口語前綴與語氣詞應正確清洗並呼叫新版 get_image_for_display() 顯示於 ST7789"""
        from PIL import Image as RealPILImage

        m = self.mod
        cases = [
            ("給我瑞士馬特洪峰的照片。", ("auto", "瑞士馬特洪峰")),
            ("找本地圖片測試。", ("local", "測試")),
            ("你可以幫我找柴犬的圖片嗎？", ("auto", "柴犬")),
            ("搜圖 柴犬", ("web", "柴犬")),
            ("找張惠妹的照片", ("auto", "張惠妹")),
            ("從本地相簿找Iris照片", ("local", "Iris")),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(m._extract_clean_image_request(text), expected)

        fake_disp = mock.MagicMock()
        fake_disp.width = 240
        fake_disp.height = 320
        rendered_img = RealPILImage.new("RGB", (240, 320), (10, 14, 23))

        with mock.patch.object(m, "disp", fake_disp), \
             mock.patch.object(
                 m.image_viewer,
                 "get_image_for_display",
                 return_value=(rendered_img, "維基百科圖庫"),
             ) as mock_get:
            self.assertTrue(m.try_handle_image_request("給我瑞士馬特洪峰的照片。"))

        mock_get.assert_called_once_with("瑞士馬特洪峰", source_mode="auto", width=240, height=320)
        self.assertEqual(m.station_state["mode"], "IMAGE_VIEW")
        self.assertIs(m.station_state["image_frame"], rendered_img)
        self.assertEqual(m.station_state["image_caption"], "瑞士馬特洪峰（維基百科圖庫）")
        self.assertIn("維基百科圖庫", self.spoken[-1])

    def test_tg_photo_projection_auth_wake_and_state(self):
        """Telegram 傳照片投影：驗證權限、喚醒休眠背光、下載最高畫質照片並設定 IMAGE_VIEW 維持 30 秒"""
        import io
        from PIL import Image as RealPILImage

        m = self.mod

        class _FakeBacklight:
            def __init__(self, initial=False):
                self.value = initial

        jpg_buf = io.BytesIO()
        RealPILImage.new("RGB", (400, 300), (50, 180, 90)).save(jpg_buf, format="JPEG")
        raw_jpg = jpg_buf.getvalue()

        fake_disp = mock.MagicMock()
        fake_disp.width = 240
        fake_disp.height = 320
        fake_bl = _FakeBacklight(initial=False)

        # 1. 未授權 Chat ID 應被攔截，不下載檔案也不改動畫面
        with mock.patch.object(m._tg_session, "get") as mock_get, \
             mock.patch.object(m, "send_tg_message") as mock_send:
            ok_unauth = m.handle_tg_photo_message({
                "chat": {"id": 123456},
                "photo": [{"file_id": "small"}, {"file_id": "large"}],
            })
        self.assertFalse(ok_unauth)
        mock_get.assert_not_called()
        mock_send.assert_not_called()
        self.assertIsNone(m.station_state["image_frame"])

        # 2. 授權 Chat ID 且螢幕處於休眠（背光關閉）：喚醒背光、更新最後活動時間、投影 30 秒並回覆指定訊息
        m.station_state["screen_on"] = False
        old_seen = time.time() - 600.0
        m.station_state["last_seen_ts"] = old_seen

        meta_resp = mock.MagicMock()
        meta_resp.json.return_value = {"ok": True, "result": {"file_path": "photos/file_42.jpg"}}
        file_resp = mock.MagicMock(content=raw_jpg)

        def _fake_tg_get(url, params=None, timeout=None):
            if url.endswith("/getFile"):
                self.assertEqual(params, {"file_id": "photo_hd_id"})
                return meta_resp
            self.assertTrue(url.endswith("/photos/file_42.jpg"))
            return file_resp

        with tempfile.TemporaryDirectory() as tmp_img_dir:
            tmp_dir_path = Path(tmp_img_dir)
            with mock.patch.object(m, "disp", fake_disp), \
                 mock.patch.object(m, "backlight", fake_bl), \
                 mock.patch.object(m.image_viewer, "LOCAL_IMAGES_DIR", tmp_dir_path), \
                 mock.patch.object(m._tg_session, "get", side_effect=_fake_tg_get), \
                 mock.patch.object(m, "send_tg_message") as mock_send:
                t_before = time.time()
                ok = m.handle_tg_photo_message({
                    "chat": {"id": 999999},
                    "photo": [{"file_id": "photo_thumb_id"}, {"file_id": "photo_hd_id"}],
                    "caption": "夕陽風景",
                })
                t_after = time.time()

            self.assertTrue(ok)
            self.assertTrue(m.station_state["screen_on"])
            self.assertTrue(fake_bl.value)
            self.assertGreaterEqual(m.station_state["last_seen_ts"], t_before)
            self.assertEqual(m.station_state["mode"], "IMAGE_VIEW")
            self.assertIsNotNone(m.station_state["image_frame"])
            self.assertEqual(m.station_state["image_frame"].size, (240, 320))
            self.assertEqual(m.station_state["image_caption"], "夕陽風景")
            self.assertGreaterEqual(m.station_state["image_until"], t_before + 29.8)
            self.assertLessEqual(m.station_state["image_until"], t_after + 30.2)

            saved_files = list(tmp_dir_path.glob("夕陽風景_*.jpg"))
            self.assertEqual(len(saved_files), 1)
            self.assertEqual(saved_files[0].read_bytes(), raw_jpg)
            mock_send.assert_called_once()
            sent_chat_id, sent_text, sent_menu = mock_send.call_args.args
            self.assertEqual(sent_chat_id, "999999")
            self.assertIsNone(sent_menu)
            self.assertIn(f"已投影至 TFT-LCD，並已存檔至 images/{saved_files[0].name}", sent_text)

            # 3. 無 caption 時應預設為 'Telegram 照片' 且檔名以 tg_ 開頭存檔
            with mock.patch.object(m, "disp", fake_disp), \
                 mock.patch.object(m, "backlight", fake_bl), \
                 mock.patch.object(m.image_viewer, "LOCAL_IMAGES_DIR", tmp_dir_path), \
                 mock.patch.object(m._tg_session, "get", side_effect=_fake_tg_get), \
                 mock.patch.object(m, "send_tg_message") as mock_send_no_cap:
                ok_no_cap = m.handle_tg_photo_message({
                    "chat": {"id": 999999},
                    "photo": [{"file_id": "photo_hd_id"}],
                })
            self.assertTrue(ok_no_cap)
            self.assertEqual(m.station_state["image_caption"], "Telegram 照片")
            tg_files = list(tmp_dir_path.glob("tg_*.jpg"))
            self.assertEqual(len(tg_files), 1)
            self.assertIn(f"已投影至 TFT-LCD，並已存檔至 images/{tg_files[0].name}", mock_send_no_cap.call_args.args[1])

    def test_image_viewer_save_telegram_photo(self):
        """image_viewer.save_telegram_photo：依格式自動存檔（JPEG/PNG/WebP）、清洗 caption，空資料回傳 None"""
        import io
        from PIL import Image as RealPILImage

        m = self.mod
        self.assertTrue(m.HAS_IMAGE_VIEWER)

        jpg_buf = io.BytesIO()
        RealPILImage.new("RGB", (64, 48), (200, 80, 40)).save(jpg_buf, format="JPEG")
        png_buf = io.BytesIO()
        RealPILImage.new("RGB", (64, 48), (40, 120, 220)).save(png_buf, format="PNG")
        webp_buf = io.BytesIO()
        RealPILImage.new("RGB", (64, 48), (80, 200, 100)).save(webp_buf, format="WEBP")

        with tempfile.TemporaryDirectory() as tmp_dir:
            save_dir = Path(tmp_dir) / "images"

            # 1. 空資料應安全回傳 None 且不建立資料夾
            self.assertIsNone(m.image_viewer.save_telegram_photo(b"", caption="empty", save_dir=save_dir))
            self.assertFalse(save_dir.exists())

            # 2. 含中文 caption 的 JPEG -> 檔名保留清洗後的中文與 .jpg 副檔名
            p_jpg = m.image_viewer.save_telegram_photo(jpg_buf.getvalue(), caption="玉山主峰！日出", save_dir=save_dir)
            self.assertIsNotNone(p_jpg)
            self.assertTrue(p_jpg.exists())
            self.assertEqual(p_jpg.parent, save_dir)
            self.assertTrue(p_jpg.name.startswith("玉山主峰_日出_"))
            self.assertEqual(p_jpg.suffix, ".jpg")
            self.assertEqual(p_jpg.read_bytes(), jpg_buf.getvalue())

            # 3. 無 caption 的 PNG -> 檔名為 tg_<timestamp>.png
            p_png = m.image_viewer.save_telegram_photo(png_buf.getvalue(), caption="", save_dir=save_dir)
            self.assertIsNotNone(p_png)
            self.assertTrue(p_png.name.startswith("tg_"))
            self.assertEqual(p_png.suffix, ".png")
            self.assertEqual(p_png.read_bytes(), png_buf.getvalue())

            # 4. 含路徑穿越字元的 WebP caption -> 仍安全落在 save_dir 內且為 .webp
            p_webp = m.image_viewer.save_telegram_photo(webp_buf.getvalue(), caption="../../evil/photo", save_dir=save_dir)
            self.assertIsNotNone(p_webp)
            self.assertEqual(p_webp.resolve().parent, save_dir.resolve())
            self.assertEqual(p_webp.suffix, ".webp")
            self.assertNotIn("..", p_webp.name)

    def test_image_viewer_local_latest_keyword_and_dispatch(self):
        """本地最新圖片口令 (__LATEST__)：語意解析、依 mtime 挑選最新檔案，以及語音/文字投影流程"""
        from PIL import Image as RealPILImage

        m = self.mod
        latest_phrases = [
            "看本地圖片",
            "顯示本地最新相片",
            "打開本機相簿剛剛的照片",
            "看一下 images 目錄照片",
        ]
        for phrase in latest_phrases:
            with self.subTest(phrase=phrase):
                self.assertEqual(m.image_viewer.extract_image_request(phrase), ("local", "__LATEST__"))
                self.assertEqual(m._extract_clean_image_request(phrase), ("local", "__LATEST__"))

        fake_disp = mock.MagicMock()
        fake_disp.width = 240
        fake_disp.height = 320

        with tempfile.TemporaryDirectory() as tmp_img_dir:
            tmp_path = Path(tmp_img_dir)
            older = tmp_path / "older_cat.jpg"
            newer = tmp_path / "newer_sunset.jpg"
            RealPILImage.new("RGB", (120, 90), (20, 20, 200)).save(older)
            RealPILImage.new("RGB", (120, 90), (220, 120, 20)).save(newer)
            os.utime(older, (1700000000, 1700000000))
            os.utime(newer, (1700001000, 1700001000))

            with mock.patch.object(m, "disp", fake_disp), \
                 mock.patch.object(m.image_viewer, "_LOCAL_IMAGE_DIRS", [tmp_path]), \
                 mock.patch.object(m.image_viewer, "fetch_web_image", side_effect=AssertionError("不得觸發網路搜尋")), \
                 mock.patch.object(m, "send_tg_message") as mock_tg:
                found = m.image_viewer.find_local_image("__LATEST__")
                self.assertEqual(found, newer)

                self.assertTrue(m.try_handle_image_request("顯示本地最新相片", tg_chat_id="999999"))
                self.assertEqual(m.station_state["mode"], "IMAGE_VIEW")
                self.assertIsNotNone(m.station_state["image_frame"])
                self.assertIn("newer_sunset.jpg", m.station_state["image_caption"])
                self.assertNotIn("__LATEST__", self.spoken[-1])
                self.assertIn("newer_sunset.jpg", self.spoken[-1])
                mock_tg.assert_called_once()
                self.assertIn("newer_sunset.jpg", mock_tg.call_args.args[1])

    def test_tg_images_panel_main_menu_and_callbacks(self):
        """Telegram 主選單圖片相簿按鈕、動態圖片面板（limit=6）與 img_latest / 單張照片 / img_close callback"""
        from PIL import Image as RealPILImage

        m = self.mod

        class _FakeBacklight:
            def __init__(self, initial=False):
                self.value = initial

        posted = []

        def _fake_post(url, json=None, timeout=None):
            posted.append((url, json))
            return mock.MagicMock(ok=True, status_code=200, text="ok")

        fake_disp = mock.MagicMock()
        fake_disp.width = 240
        fake_disp.height = 320
        fake_bl = _FakeBacklight(initial=False)

        with tempfile.TemporaryDirectory() as tmp_img_dir:
            tmp_path = Path(tmp_img_dir)
            # 建立 7 張本地照片（含 1 張超長中文檔名），驗證 limit=6 與 callback_data <= 64 bytes
            names = [
                "img_1.jpg",
                "img_2.jpg",
                "img_3.jpg",
                "img_4.jpg",
                "img_5.jpg",
                "超長中文相簿名稱測試超過六十四位元組上限不會爆掉_20261230_160500.jpg",
                "img_7_latest.jpg",
            ]
            base_ts = 1700000000
            for idx, name in enumerate(names):
                p = tmp_path / name
                RealPILImage.new("RGB", (100, 100), (idx * 30, 120, 200)).save(p)
                os.utime(p, (base_ts + idx * 10, base_ts + idx * 10))

            with mock.patch.object(m, "disp", fake_disp), \
                 mock.patch.object(m, "backlight", fake_bl), \
                 mock.patch.object(m.image_viewer, "LOCAL_IMAGES_DIR", tmp_path), \
                 mock.patch.object(m._tg_session, "post", side_effect=_fake_post):
                # 1. 主選單 ReplyKeyboard 應含「🖼️ 圖片相簿」按鈕
                m.send_tg_message("999999", "主選單", "main")
                main_kb = posted[-1][1]["reply_markup"]["keyboard"]
                main_texts = [btn["text"] for row in main_kb for btn in row]
                self.assertIn("🖼️ 圖片相簿", main_texts)

                # 2. 開啟圖片控制面板：驗證說明文字與 InlineKeyboard（最新按鈕 + 6 張照片 + 關閉按鈕）
                posted.clear()
                panel_text = m.build_images_panel_text(limit=6)
                self.assertIn("直接傳送照片給機器人，會自動投影至 TFT-LCD 並存入本地 images/ 目錄", panel_text)
                m.send_tg_message("999999", panel_text, "images")
                inline_rows = posted[-1][1]["reply_markup"]["inline_keyboard"]
                all_btns = [btn for row in inline_rows for btn in row]
                self.assertIn({"text": "🖼️ 顯示最新本地照片", "callback_data": "img_latest"}, all_btns)
                self.assertIn({"text": "✖️ 關閉螢幕圖片", "callback_data": "img_close"}, all_btns)

                photo_btns = [
                    btn for btn in all_btns
                    if btn["callback_data"].startswith(("img_show:", "img_h:"))
                ]
                self.assertEqual(len(photo_btns), 6)
                self.assertIn("img_7_latest.jpg", photo_btns[0]["text"])
                for btn in all_btns:
                    self.assertLessEqual(len(btn["callback_data"].encode("utf-8")), 64)

                # 3. 點擊 img_latest -> 喚醒休眠背光並投影最新照片 img_7_latest.jpg
                m.station_state["screen_on"] = False
                fake_bl.value = False
                ok_latest = m.handle_tg_callback_query({
                    "id": "cb_latest",
                    "data": "img_latest",
                    "message": {"message_id": 20, "chat": {"id": 999999}},
                })
                self.assertTrue(ok_latest)
                self.assertTrue(m.station_state["screen_on"])
                self.assertTrue(fake_bl.value)
                self.assertEqual(m.station_state["mode"], "IMAGE_VIEW")
                self.assertEqual(m.station_state["image_caption"], "img_7_latest.jpg")

                # 4. 點擊超長中文檔名對應按鈕 (img_h:...) -> 正確投影該張照片
                long_btn = photo_btns[1]
                self.assertTrue(long_btn["callback_data"].startswith("img_h:"))
                ok_specific = m.handle_tg_callback_query({
                    "id": "cb_long",
                    "data": long_btn["callback_data"],
                    "message": {"message_id": 21, "chat": {"id": 999999}},
                })
                self.assertTrue(ok_specific)
                self.assertEqual(m.station_state["mode"], "IMAGE_VIEW")
                self.assertEqual(m.station_state["image_caption"], names[5])

                # 5. 點擊 img_close -> 清除 image_frame 並切回 DASHBOARD
                ok_close = m.handle_tg_callback_query({
                    "id": "cb_close",
                    "data": "img_close",
                    "message": {"message_id": 22, "chat": {"id": 999999}},
                })
                self.assertTrue(ok_close)
                self.assertEqual(m.station_state["mode"], "DASHBOARD")
                self.assertIsNone(m.station_state["image_frame"])
                self.assertEqual(m.station_state["image_until"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
