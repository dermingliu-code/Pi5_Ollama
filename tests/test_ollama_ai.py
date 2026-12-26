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
    _make_mod("PIL", Image=_DummyObj, ImageDraw=_DummyObj, ImageFont=_DummyObj)
    _make_mod("PIL.Image", new=lambda *a, **kw: _DummyObj(), fromarray=lambda *a, **kw: _DummyObj())
    _make_mod("PIL.ImageDraw", Draw=lambda *a, **kw: _DummyObj())
    _make_mod("PIL.ImageFont", truetype=lambda *a, **kw: _DummyObj(), load_default=lambda: _DummyObj())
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

        m.music_state["thread"] = None
        m.music_state["proc"] = None
        m.music_state["current_song"] = None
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
