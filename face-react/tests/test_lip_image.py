"""「lip 画像を使う」(話す時だけ characters/lip.png か lip.jpg の顔にする) のテスト。GPU もモデルも使わない。

実行: python tests/test_lip_image.py
"""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chatbot_api  # noqa: E402
from chatbot_api import ChatbotPortraitServer, find_lip_image  # noqa: E402


class FakeInferencer:
    """真っ黒な画像は「顔が見つからない」ことにする (本物と同じく、preload は例外にならない)。"""

    def __init__(self):
        self.psi = None

    def preload_chatbot_avatar(self, avatar_path, crop_factor, warmup):
        image = np.array(Image.open(avatar_path).convert("RGB")) if isinstance(avatar_path, str) else avatar_path
        self.psi = types.SimpleNamespace(src_rgb=image)

    def get_face_bboxes(self, image):
        return [] if image.max() == 0 else [(0, 0, 9, 9)]


class Server:
    _preload_lip = ChatbotPortraitServer._preload_lip
    _preload_lip_source = ChatbotPortraitServer._preload_lip_source
    set_lip_image = ChatbotPortraitServer.set_lip_image
    set_idle_avatar = ChatbotPortraitServer.set_idle_avatar
    reload_idle_avatar = ChatbotPortraitServer.reload_idle_avatar

    def __init__(self, avatar_path):
        self.avatar_path = str(avatar_path)
        self.crop_factor = 2.0
        self.lip_image_enabled = False
        self.inferencer = FakeInferencer()
        self.reload_idle_avatar()
        self._preload_lip()

    def _compute_hybrid_src_alpha(self, psi, path):
        pass

    def invalidate_mask_cache(self):
        pass


class LipImageTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        patch = mock.patch.object(chatbot_api, "find_lip_image", lambda: find_lip_image(self.dir))
        patch.start()
        self.addCleanup(patch.stop)
        self.face = self.image("face.png", "white", 64)

    def image(self, name, color, width, height=None):
        Image.new("RGB", (width, height or width), color).save(self.dir / name)
        return self.dir / name

    def assert_face_only(self, server):
        self.assertFalse(server.lip_image_enabled)
        self.assertEqual(server.lip_avatar_path, server.avatar_path)
        self.assertEqual(server.lip_psi.src_rgb.min(), 255)
        self.assertIs(server.inferencer.psi, server.idle_psi)

    def test_png_is_preferred_over_jpg(self):
        self.assertIsNone(find_lip_image(self.dir))
        jpg = self.image("lip.jpg", "red", 64)
        self.assertEqual(find_lip_image(self.dir), jpg)
        png = self.image("lip.png", "red", 64)
        self.assertEqual(find_lip_image(self.dir), png)

    def test_on_uses_lip_image_at_the_face_size_and_off_restores(self):
        lip = self.image("lip.png", "red", 32)
        server = Server(self.face)
        self.assert_face_only(server)
        server.set_lip_image(True)
        self.assertEqual(server.lip_avatar_path, str(lip))
        self.assertEqual(server.lip_psi.src_rgb.shape, (64, 64, 3))
        self.assertEqual(server.lip_psi.src_rgb[0, 0].tolist(), [255, 0, 0])
        self.assertEqual(server.idle_psi.src_rgb.min(), 255)
        self.assertIs(server.inferencer.psi, server.idle_psi)
        server.set_idle_avatar(str(self.image("face2.png", "white", 48)))
        self.assertEqual(server.lip_avatar_path, str(lip))
        self.assertEqual(server.lip_psi.src_rgb.shape, (48, 48, 3))
        server.set_lip_image(False)
        self.assert_face_only(server)

    def test_unusable_lip_image_stays_off_with_a_reason(self):
        server = Server(self.face)
        for prepare, reason in (
            (lambda: None, "not found"),
            (lambda: self.image("lip.png", "black", 64), "no face"),
            (lambda: self.image("lip.png", "red", 64, 32), "aspect ratio"),
        ):
            prepare()
            with self.assertRaisesRegex(ValueError, reason):
                server.set_lip_image(True)
            self.assert_face_only(server)
            self.assertIn(reason, server.lip_image_error)
        self.image("lip.png", "red", 64)
        server.set_lip_image(True)
        self.assertIsNone(server.lip_image_error)


if __name__ == "__main__":
    unittest.main()
