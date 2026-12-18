# -*- coding: utf-8 -*-
"""test_load_avatar_image.py — "Load Face Image" (POST /debug/avatar_image) の保存と差し戻し。

実行: python tests/test_load_avatar_image.py
"""

import io
import os
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chatbot_api import ChatbotPortraitServer, remember_avatar, saved_avatar_for  # noqa: E402


def png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "white").save(buf, format="PNG")
    return buf.getvalue()


class FakeServer:
    load_avatar_image = ChatbotPortraitServer.load_avatar_image
    _save_uploaded_image = staticmethod(ChatbotPortraitServer._save_uploaded_image)

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.avatar_path = "old.png"
        self.lip_avatar_path = "old.png"
        self.idle_psi = "old-psi"
        self.lip_psi = "old-psi"
        self.inferencer = type("Inferencer", (), {"psi": "old-psi"})()
        self.mask_invalidated = 0

    def invalidate_mask_cache(self):
        self.mask_invalidated += 1

    def set_idle_avatar(self, path: str) -> dict:
        self.avatar_path = self.lip_avatar_path = path
        self.idle_psi = self.inferencer.psi = "half-loaded"
        if self.fail:
            raise RuntimeError("no face detected")
        return {"avatar_path": path}


class LoadAvatarImageTest(unittest.TestCase):
    def test_saves_png_and_switches(self):
        with tempfile.TemporaryDirectory() as tmp:
            server = FakeServer()
            result = server.load_avatar_image(png_bytes(), "my face.PNG", Path(tmp))
            saved = Path(result["avatar_path"])
            self.assertTrue(saved.exists())
            self.assertEqual(saved.suffix, ".png")
            self.assertEqual(saved.parent, Path(tmp))

    def test_rejects_bad_type_and_bad_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            server = FakeServer()
            with self.assertRaises(ValueError):
                server.load_avatar_image(png_bytes(), "face.gif", Path(tmp))
            with self.assertRaises(ValueError):
                server.load_avatar_image(b"not an image", "face.png", Path(tmp))
            self.assertEqual(list(Path(tmp).iterdir()), [])
            self.assertEqual(server.avatar_path, "old.png")

    def test_failure_keeps_previous_face(self):
        with tempfile.TemporaryDirectory() as tmp:
            server = FakeServer(fail=True)
            with self.assertRaises(RuntimeError):
                server.load_avatar_image(png_bytes(), "face.png", Path(tmp))
            self.assertEqual(server.avatar_path, "old.png")
            self.assertEqual(server.idle_psi, "old-psi")
            self.assertEqual(server.inferencer.psi, "old-psi")
            self.assertEqual(list(Path(tmp).iterdir()), [])


class SavedAvatarTest(unittest.TestCase):
    def test_reused_only_for_the_same_character_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pointer = tmp / "current.json"
            face = tmp / "face-1.png"
            face.write_bytes(png_bytes())
            self.assertIsNone(saved_avatar_for(Path("chars/a.png"), pointer))
            remember_avatar(Path("chars/a.png"), str(face), pointer)
            self.assertEqual(saved_avatar_for(Path("chars/a.png"), pointer), str(face))
            # character.yaml の image を変えた / 別キャラ → yaml の顔に戻る
            self.assertIsNone(saved_avatar_for(Path("chars/b.png"), pointer))
            # character.yaml の画像ファイル自体を上書きした → yaml の顔に戻る
            char = tmp / "char.png"
            char.write_bytes(png_bytes())
            remember_avatar(char, str(face), pointer)
            self.assertEqual(saved_avatar_for(char, pointer), str(face))
            os.utime(char, ns=(char.stat().st_atime_ns, char.stat().st_mtime_ns + 1_000_000_000))
            self.assertIsNone(saved_avatar_for(char, pointer))
            remember_avatar(Path("chars/a.png"), str(face), pointer)
            # 保存した画像が消えていたら使わない
            face.unlink()
            self.assertIsNone(saved_avatar_for(Path("chars/a.png"), pointer))
            pointer.write_text("{broken", encoding="utf-8")
            self.assertIsNone(saved_avatar_for(Path("chars/a.png"), pointer))


if __name__ == "__main__":
    unittest.main()
