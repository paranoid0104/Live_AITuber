"""BiRefNet の切り替え (設定画面のチェック) のテスト。GPU もモデルも使わない。

実行: python tests/test_birefnet_switch.py
"""

import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chatbot_api  # noqa: E402
from chatbot_api import ChatbotPortraitServer, saved_birefnet_choice  # noqa: E402


class FakeMatting:
    gate = threading.Event()
    device = "cpu"

    def __init__(self):
        self.gate.wait(5)
        self.enabled = True

    def warm(self, image):
        pass

    def infer(self, image):
        return np.full(image.shape[:2], 7, dtype=np.uint8)


class BrokenMatting:
    def __init__(self):
        raise OSError("no network")


class Server:
    """ChatbotPortraitServer から切り替えに関わる部分だけを生やした最小 self。"""

    matting_active = ChatbotPortraitServer.matting_active
    invalidate_mask_cache = ChatbotPortraitServer.invalidate_mask_cache
    _load_birefnet = ChatbotPortraitServer._load_birefnet
    set_birefnet = ChatbotPortraitServer.set_birefnet
    birefnet_state = ChatbotPortraitServer.birefnet_state

    def __init__(self, avatar_path):
        self.avatar_path = avatar_path
        self.matting = self.matting_worker = self.birefnet_error = None
        self.hybrid_alpha_enabled = self.birefnet_wanted = self.birefnet_loading = False


def wait_load():
    for thread in threading.enumerate():
        if thread.name == "birefnet-load":
            thread.join(5)


class SwitchTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        path = str(Path(self.tmp.name) / "face.png")
        Image.new("RGB", (8, 8), "white").save(path)
        self.server = Server(path)
        FakeMatting.gate.clear()

    def test_on_loads_in_background_then_masks(self):
        with mock.patch.object(chatbot_api, "BiRefNetMatting", FakeMatting):
            self.server.set_birefnet(True)
            self.assertEqual(self.server.birefnet_state(), "loading")
            self.assertFalse(self.server.matting_active())
            FakeMatting.gate.set()
            wait_load()
        self.assertEqual(self.server.birefnet_state(), "on")
        self.assertTrue(self.server.matting_active())
        self.server.set_birefnet(False)
        self.assertEqual(self.server.birefnet_state(), "off")
        self.assertFalse(self.server.matting_active())

    def test_off_while_loading_stays_off(self):
        with mock.patch.object(chatbot_api, "BiRefNetMatting", FakeMatting):
            self.server.set_birefnet(True)
            self.server.set_birefnet(False)
            FakeMatting.gate.set()
            wait_load()
        self.assertFalse(self.server.matting_active())
        self.server.set_birefnet(True)
        self.assertEqual(self.server.birefnet_state(), "on")

    def test_failure_is_reported_and_can_be_retried(self):
        with mock.patch.object(chatbot_api, "BiRefNetMatting", BrokenMatting):
            self.server.set_birefnet(True)
            wait_load()
        self.assertEqual(self.server.birefnet_state(), "error")
        self.assertIn("no network", self.server.birefnet_error)
        self.assertFalse(self.server.matting_active())
        FakeMatting.gate.set()
        with mock.patch.object(chatbot_api, "BiRefNetMatting", FakeMatting):
            self.server.set_birefnet(True)
            wait_load()
        self.assertEqual(self.server.birefnet_state(), "on")

    def test_saved_choice(self):
        path = Path(self.tmp.name) / "birefnet.json"
        self.assertIsNone(saved_birefnet_choice(path))
        for text, expected in (('{"enabled": true}', True), ('{"enabled": false}', False), ("[]", None), ("{", None)):
            path.write_text(text, encoding="utf-8")
            self.assertIs(saved_birefnet_choice(path), expected)


if __name__ == "__main__":
    unittest.main()
