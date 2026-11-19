import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

import chatbot_api as c
from character_config import FaceCharacter

FAKE_CHARACTER = FaceCharacter("ユイ", "ユイ", Path("face.png"), "yui_sbv2", 0, {})


class _FakeServer:
    """TTS とセッション生成だけを持つ偽サーバー (GPU・モデルを読み込まない)。"""

    tts_engine = "fake"
    tts_base_url = ""
    use_brain = True
    brain_base_url = ""
    last_brain_emotion = None

    def __init__(self, *args, **kwargs):
        pass

    def synthesize_tts(self, tts_request):
        return b"RIFF", ".wav", 1.0

    def create_speech_session_from_audio_bytes(self, **kwargs):
        return types.SimpleNamespace(
            session_id="s1", text=kwargs["text"], reading=None, audio_path="", duration_ms=1.0,
            fps=30, base_t=0.0, idle_emotion_mode=None, pose_prepare_ms=0.0, timeline=[],
            action=kwargs.get("action"),
        )

    def generate_brain_reply(self, *args, **kwargs):
        raise AssertionError("NG ワードは brain に渡してはいけない")


def _fake_viewer_db(level: int):
    viewer = {"display_name": "テスト視聴者", "level": level, "affinity": 0, "comment_count": 0}
    return types.SimpleNamespace(
        ensure_viewer=lambda *a, **k: dict(viewer),
        add_comment_exp=lambda *a, **k: dict(viewer),
        check_secret=lambda text, lv: (
            {"keyword": "禁止語", "unlocked": lv >= 10, "text": "機密の答え", "required_level": 10}
            if "禁止語" in text else None
        ),
    )


class ProhibitedOverSecretTests(unittest.TestCase):
    """NG 辞書と機密キーワードの両方に載る語は、視聴者レベルに関係なく NG 応答になる
    (2026-09-22: レベル19の視聴者に「禁止語」の機密解禁文が返り、NG 辞書が効かなかった)。"""

    def setUp(self):
        for target, value in [
            ("ChatbotPortraitServer", _FakeServer),
            ("viewer_db", _fake_viewer_db(level=19)),
            ("load_prohibited_terms_dictionary", lambda: ["禁止語"]),
        ]:
            patcher = mock.patch.object(c, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        guard = mock.patch.object(c.input_guard, "check_input", return_value=None)
        guard.start()
        self.addCleanup(guard.stop)
        self.client = TestClient(c.create_app(FAKE_CHARACTER))
        self.body = {"text": "禁止語", "platform": "youtube", "user_id": "U1", "input_origin": "youtube"}

    def test_complete_speak_returns_prohibited_reply(self):
        payload = self.client.post("/chat/complete_speak", json=self.body).json()
        self.assertTrue(payload["prohibited"])
        self.assertEqual(payload["llm_reply"], c.PROHIBITED_TERMS_REPLY)
        self.assertEqual(payload["action"], c.PROHIBITED_TERMS_ACTION)

    def test_secret_still_works_for_words_not_in_ng_dictionary(self):
        with mock.patch.object(c, "load_prohibited_terms_dictionary", lambda: []):
            payload = self.client.post("/chat/complete_speak", json=self.body).json()
        self.assertEqual(payload["llm_reply"], "機密の答え")


if __name__ == "__main__":
    unittest.main()
