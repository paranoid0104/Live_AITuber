import json
import sys
import types
import unittest
import unittest.mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import chatbot_api as c


class ChatSourceTests(unittest.TestCase):
    """brain /api/chat の source (chat/asr) 判別用フィールドの配線を検証する。

    背景: brain の ChatRequest.source ("chat"/"asr"、既定 "chat") は音声入力(STT)
    経由のコメントを区別するために追加された。フロント (App.tsx) は conductor の
    source ("stt"/"youtube"/未指定) を 'asr'/'chat' に正規化して送ってくる想定だが、
    face-react 側 (ChatSpeakRequest.source / normalize_chat_source) でも壊れた値を
    'chat' に丸めて防御する。
    """

    def test_normalize_chat_source_defaults_to_chat(self):
        self.assertEqual(c.normalize_chat_source(c.ChatSpeakRequest(text="hi")), "chat")

    def test_normalize_chat_source_passes_through_asr(self):
        self.assertEqual(c.normalize_chat_source(c.ChatSpeakRequest(text="hi", source="asr")), "asr")

    def test_normalize_chat_source_rounds_unknown_values_to_chat(self):
        self.assertEqual(c.normalize_chat_source(c.ChatSpeakRequest(text="hi", source="stt")), "chat")
        self.assertEqual(c.normalize_chat_source(c.ChatSpeakRequest(text="hi", source="")), "chat")

    def test_generate_brain_reply_sends_normalized_source(self):
        """軽量フェイク self と実関数呼び出しの流儀 (軽量フェイク self + 実関数呼び出し、
        urllib.request.urlopen を差し替えて payload を捕捉する)。"""
        captured: dict = {}

        class _FakeUrlResponse:
            def __init__(self, body: bytes):
                self._body = body

            def __enter__(self):
                return self

            def __exit__(self, *exc_info):
                return False

            def read(self):
                return self._body

        def _fake_urlopen(request, timeout=None):
            captured["body"] = json.loads(request.data.decode("utf-8"))
            return _FakeUrlResponse(json.dumps({"text": "うん"}, ensure_ascii=False).encode("utf-8"))

        fake_server = types.SimpleNamespace(brain_base_url="http://127.0.0.1:8765")

        with unittest.mock.patch.object(c.urllib.request, "urlopen", side_effect=_fake_urlopen):
            c.ChatbotPortraitServer.generate_brain_reply(
                fake_server, c.ChatCompleteSpeakRequest(text="こんにちは")
            )
            self.assertEqual(captured["body"]["source"], "chat")

            c.ChatbotPortraitServer.generate_brain_reply(
                fake_server, c.ChatCompleteSpeakRequest(text="こんにちは", source="asr")
            )
            self.assertEqual(captured["body"]["source"], "asr")


if __name__ == "__main__":
    unittest.main()
