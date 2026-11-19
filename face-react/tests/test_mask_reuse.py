# -*- coding: utf-8 -*-
"""test_mask_reuse.py — BiRefNet マスク間引き再利用 (pack_with_mask) のテスト。

pack_with_mask は reuse_frames フレームに1回だけ matting.infer() を呼び、
残りは直近マスクを再利用する (2026-07-13)。hair 切替 (set_idle_avatar) 相当の
invalidate_mask_cache() で即時に再推論へ戻ることも確認する。

実行: python tests/test_mask_reuse.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from birefnet_matting import MASK_PACK_WIDTH  # noqa: E402
from chatbot_api import ChatbotPortraitServer  # noqa: E402


class FakeMatting:
    def __init__(self):
        self.enabled = True
        self.infer_count = 0

    def infer(self, image: np.ndarray) -> np.ndarray:
        self.infer_count += 1
        return np.full(image.shape[:2], self.infer_count, dtype=np.uint8)


class MaskReuseHarness:
    """ChatbotPortraitServer.pack_with_mask を GPU 初期化なしで動かす最小 self。"""

    matting_active = ChatbotPortraitServer.matting_active
    invalidate_mask_cache = ChatbotPortraitServer.invalidate_mask_cache
    # pack_with_mask はマスク選択ロジックを _compute_mask に委譲している
    # (composite_with_mask と共有するための 2026-08-02 リファクタ) ので、
    # こちらも一緒に生やしておかないと AttributeError になる。
    _compute_mask = ChatbotPortraitServer._compute_mask
    pack_with_mask = ChatbotPortraitServer.pack_with_mask

    def __init__(self, reuse_frames: int):
        self.matting = FakeMatting()
        self.matting_worker = None
        self.mask_reuse_frames = reuse_frames
        self._mask_reuse_left = 0
        self._cached_mask = None


def frame(size: int = 8) -> np.ndarray:
    return np.zeros((size, size, 3), dtype=np.uint8)


class TestMaskReuse(unittest.TestCase):
    def test_reuse_3_infers_once_per_3_frames(self):
        server = MaskReuseHarness(reuse_frames=3)
        for _ in range(9):
            server.pack_with_mask(frame())
        self.assertEqual(server.matting.infer_count, 3)

    def test_reuse_1_infers_every_frame(self):
        server = MaskReuseHarness(reuse_frames=1)
        for _ in range(5):
            server.pack_with_mask(frame())
        self.assertEqual(server.matting.infer_count, 5)

    def test_reused_mask_is_the_cached_one(self):
        server = MaskReuseHarness(reuse_frames=3)
        first = server.pack_with_mask(frame())
        second = server.pack_with_mask(frame())
        # pack は (H, W + MASK_PACK_WIDTH, 3)。W列目以降がマスク。どちらも
        # 1回目の推論結果 (値1)。
        self.assertTrue((first[:, 8:, 0] == 1).all())
        self.assertTrue((second[:, 8:, 0] == 1).all())

    def test_invalidate_forces_reinfer(self):
        server = MaskReuseHarness(reuse_frames=3)
        server.pack_with_mask(frame())
        server.invalidate_mask_cache()
        packed = server.pack_with_mask(frame())
        self.assertEqual(server.matting.infer_count, 2)
        self.assertTrue((packed[:, 8:, 0] == 2).all())

    def test_shape_change_forces_reinfer(self):
        server = MaskReuseHarness(reuse_frames=3)
        server.pack_with_mask(frame(8))
        server.pack_with_mask(frame(16))
        self.assertEqual(server.matting.infer_count, 2)

    def test_packed_layout_is_side_by_side(self):
        server = MaskReuseHarness(reuse_frames=2)
        packed = server.pack_with_mask(frame(8))
        self.assertEqual(packed.shape, (8, 8 + MASK_PACK_WIDTH, 3))

    def test_async_worker_branch_is_used_when_present(self):
        class FakeWorker:
            def __init__(self):
                self.calls = 0
                self.invalidated = 0

            def get_mask(self, image):
                self.calls += 1
                return np.full(image.shape[:2], 77, dtype=np.uint8)

            def invalidate(self):
                self.invalidated += 1

        server = MaskReuseHarness(reuse_frames=2)
        server.matting_worker = FakeWorker()
        packed = server.pack_with_mask(frame(8))
        self.assertTrue((packed[:, 8:, 0] == 77).all())
        self.assertEqual(server.matting.infer_count, 0)  # 同期経路は使われない
        server.invalidate_mask_cache()
        self.assertEqual(server.matting_worker.invalidated, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
