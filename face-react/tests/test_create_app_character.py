import io
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chatbot_api as c
import config_store as cs
from character_config import FaceCharacter

CHARACTER = FaceCharacter("ユイ", "ユイ", Path("face.png"), "yui_sbv2", 3, {"joy": "Happy"})


class _FakeServer:
    instances: list = []

    def __init__(self, *args, **kwargs):
        self.kwargs = kwargs
        _FakeServer.instances.append(self)


class _SessionlessServer(_FakeServer):
    sessions: dict = {}


class CreateAppCharacterTests(unittest.TestCase):
    def test_speech_routes_reject_unknown_session_and_zero_fps(self):
        from fastapi.testclient import TestClient

        before = (c._CHARACTER_NAME, c._DEFAULT_RESERVED_VIEWER_NAMES, cs.load_emotion_tts_style_config())
        try:
            with mock.patch.object(c, "ChatbotPortraitServer", _SessionlessServer):
                client = TestClient(c.create_app(CHARACTER))
            for url in ("/speech/timeline/missing", "/speech/audio/missing",
                        "/speech/frame/missing.jpg", "/speech/frame/missing.png"):
                self.assertEqual(client.get(url).status_code, 404, url)
            r = client.post("/speech/upload", data={"text": "こんにちは", "fps": "0"},
                            files={"audio": ("a.wav", b"RIFF", "audio/wav")})
            self.assertEqual(r.status_code, 422)
        finally:
            c._CHARACTER_NAME, c._DEFAULT_RESERVED_VIEWER_NAMES = before[0], before[1]
            cs._EMOTION_TTS_STYLE = before[2]

    def test_create_app_wires_character(self):
        before = (c._CHARACTER_NAME, c._DEFAULT_RESERVED_VIEWER_NAMES, cs.load_emotion_tts_style_config())
        try:
            with mock.patch.object(c, "ChatbotPortraitServer", _FakeServer):
                c.create_app(CHARACTER)
            self.assertEqual(_FakeServer.instances[-1].kwargs["avatar_path"], str(Path("face.png")))
            self.assertNotIn("lip_avatar_path", _FakeServer.instances[-1].kwargs)
            self.assertTrue(c.is_reserved_viewer_name("ユイ"))
            self.assertFalse(c.is_reserved_viewer_name("ハナ"))
            style = cs.load_emotion_tts_style_config()
            self.assertEqual((style["model_name"], style["style_map"]), ("yui_sbv2", {"joy": "Happy"}))
            self.assertEqual(c.emotion_tts_params(None, style=False)["speaker_id"], 3)
        finally:
            c._CHARACTER_NAME, c._DEFAULT_RESERVED_VIEWER_NAMES = before[0], before[1]
            cs._EMOTION_TTS_STYLE = before[2]

    def test_startup_face_comes_first_and_falls_back_to_the_yaml_image(self):
        before = (c._CHARACTER_NAME, c._DEFAULT_RESERVED_VIEWER_NAMES, cs.load_emotion_tts_style_config())

        class _NoFace(_FakeServer):
            def __init__(self, avatar_path, **kwargs):
                if avatar_path == "bad.jpg":
                    raise RuntimeError("no face")
                super().__init__(avatar_path=avatar_path, **kwargs)

        try:
            with mock.patch.object(c, "ChatbotPortraitServer", _NoFace), \
                    mock.patch.object(c, "saved_avatar_for", lambda image: "loaded.png"):
                for startup, used in ((Path("face.jpg"), "face.jpg"), (Path("bad.jpg"), "face.png"), (None, "loaded.png")):
                    c.create_app(CHARACTER, startup_face=startup)
                    self.assertEqual(_FakeServer.instances[-1].kwargs["avatar_path"], used)
        finally:
            c._CHARACTER_NAME, c._DEFAULT_RESERVED_VIEWER_NAMES = before[0], before[1]
            cs._EMOTION_TTS_STYLE = before[2]

    def test_main_requires_character(self):
        with mock.patch.object(sys, "argv", ["chatbot_api.py"]):
            with self.assertRaises(SystemExit):
                c.main()

    def test_generate_brain_reply_posts_chat_contract(self):
        seen = {}

        class _Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(req, timeout=0):
            seen["url"] = req.full_url
            seen["body"] = json.loads(req.data.decode("utf-8"))
            return _Resp(json.dumps({
                "text": "こんにちは", "emotion": {"primary": "joy", "intensity": 0.6},
                "display_emotion": {"primary": "joy", "intensity": 0.5}, "mode": "normal", "model": "m1",
            }).encode("utf-8"))

        me = types.SimpleNamespace(brain_base_url="http://127.0.0.1:8765", last_brain_emotion=None)
        request = c.ChatCompleteSpeakRequest(text="やあ", author_name="太郎")
        with mock.patch.object(c.urllib.request, "urlopen", fake_urlopen):
            reply, model, _ = c.ChatbotPortraitServer.generate_brain_reply(me, request)
        self.assertEqual((reply, model), ("こんにちは", "brain:m1"))
        self.assertEqual(seen["url"], "http://127.0.0.1:8765/api/chat")
        self.assertEqual(seen["body"]["message"], "やあ")
        self.assertEqual(seen["body"]["speaker"], "太郎")
        self.assertNotIn("rap_mode", seen["body"])
        self.assertEqual(me.last_brain_emotion["emotion"]["primary"], "joy")


if __name__ == "__main__":
    unittest.main()
