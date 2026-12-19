"""「lip 画像を使う」(話す時だけ characters/lip.png か lip.jpg の顔にする) のテスト。GPU もモデルも使わない。

実行: python tests/test_lip_image.py
"""

import io
import os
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
from chatbot_api import (  # noqa: E402
    ChatbotPortraitServer, default_lip_image, find_lip_image, lip_image_on_at_start, remember_avatar,
    startup_face_image,
)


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
    load_lip_image = ChatbotPortraitServer.load_lip_image
    _save_uploaded_image = staticmethod(ChatbotPortraitServer._save_uploaded_image)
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
        self.pointer = self.dir / "uploads" / "current_lip.json"
        patch = mock.patch.object(chatbot_api, "find_lip_image", lambda: self.find())
        patch.start()
        self.addCleanup(patch.stop)
        self.face = self.image("face.png", "white", 64)

    def find(self):
        return find_lip_image(self.dir, self.pointer)

    def upload(self, server, color, width=64, height=None):
        buf = io.BytesIO()
        Image.new("RGB", (width, height or width), color).save(buf, format="PNG")
        return server.load_lip_image(buf.getvalue(), "my lip.png", self.dir / "uploads")

    def image(self, name, color, width, height=None):
        Image.new("RGB", (width, height or width), color).save(self.dir / name)
        return self.dir / name

    def assert_face_only(self, server):
        self.assertFalse(server.lip_image_enabled)
        self.assertEqual(server.lip_avatar_path, server.avatar_path)
        self.assertEqual(server.lip_psi.src_rgb.min(), 255)
        self.assertIs(server.inferencer.psi, server.idle_psi)

    def test_png_is_preferred_over_jpg(self):
        self.assertIsNone(self.find())
        jpg = self.image("lip.jpg", "red", 64)
        self.assertEqual(self.find(), jpg)
        png = self.image("lip.png", "red", 64)
        self.assertEqual(self.find(), png)

    def test_startup_uses_the_pictures_in_the_characters_folder(self):
        chars = self.dir / "characters"
        (chars / "mio").mkdir(parents=True)
        root_yaml, own_yaml = self.dir / "character.yaml", chars / "mio" / "character.yaml"
        choice = chars / "lip_image.json"
        self.assertIsNone(startup_face_image(root_yaml, chars))
        face = self.image("characters/face.jpg", "white", 64)
        self.assertEqual(startup_face_image(root_yaml, chars), face)
        self.assertIsNone(startup_face_image(own_yaml, chars))  # -Character のキャラは自分の顔
        self.assertFalse(lip_image_on_at_start(str(face), chars, choice))
        self.image("characters/lip.jpg", "red", 64)
        self.assertTrue(lip_image_on_at_start(str(face), chars, choice))
        self.assertFalse(lip_image_on_at_start(str(self.face), chars, choice))
        choice.write_text('{"enabled": false}', encoding="utf-8")  # 自分でオフにしたらオフのまま
        self.assertFalse(lip_image_on_at_start(str(face), chars, choice))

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

    def test_loaded_image_turns_it_on_and_wins_over_the_characters_folder(self):
        default = self.image("lip.png", "red", 64)
        server = Server(self.face)
        path = self.upload(server, "blue")["lip_avatar_path"]
        self.assertTrue(server.lip_image_enabled)
        self.assertEqual(server.lip_psi.src_rgb[0, 0].tolist(), [0, 0, 255])
        self.assertIs(server.inferencer.psi, server.idle_psi)
        remember_avatar(default_lip_image(self.dir), path, self.pointer)
        server.set_lip_image(False)
        self.assert_face_only(server)
        server.set_lip_image(True)
        self.assertEqual(server.lip_avatar_path, path)
        # characters/lip.png を保存し直したら、そちらに戻る
        stat = default.stat()
        os.utime(default, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
        self.assertEqual(self.find(), default)

    def test_loaded_image_works_without_a_characters_lip_image(self):
        server = Server(self.face)
        path = self.upload(server, "blue")["lip_avatar_path"]
        remember_avatar(default_lip_image(self.dir), path, self.pointer)
        self.assertEqual(self.find(), Path(path))

    def test_rejected_upload_keeps_the_current_lip_image(self):
        server = Server(self.face)
        good = self.upload(server, "blue")["lip_avatar_path"]
        for args in (("black",), ("red", 64, 32)):
            with self.assertRaises(ValueError):
                self.upload(server, *args)
        with self.assertRaises(ValueError):
            server.load_lip_image(b"not an image", "a.png", self.dir / "uploads")
        self.assertEqual(server.lip_avatar_path, good)
        self.assertTrue(server.lip_image_enabled)
        self.assertEqual(server.lip_psi.src_rgb[0, 0].tolist(), [0, 0, 255])
        self.assertIs(server.inferencer.psi, server.idle_psi)
        self.assertEqual([p.name for p in (self.dir / "uploads").iterdir()], [Path(good).name])


if __name__ == "__main__":
    unittest.main()
