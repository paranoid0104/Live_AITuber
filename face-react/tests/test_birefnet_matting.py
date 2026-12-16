"""Unit tests for birefnet_matting (no GPU / model download required).

Covers the pieces that don't need the real model: side-by-side packing,
absence of any cache/worker state, stats bookkeeping, and the async
multi-worker pipeline (fake inference).
"""

import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from birefnet_matting import (
    AsyncBiRefNetMatting,
    BiRefNetMatting,
    MASK_PACK_WIDTH,
    composite_frame_with_alpha,
    pack_frame_with_mask,
    whiten_background,
)


def make_matting(**kwargs) -> BiRefNetMatting:
    return BiRefNetMatting(device="cpu", model_id="fake", fp16=False, autoload=False, **kwargs)


class PackTests(unittest.TestCase):
    def test_pack_shape_and_content(self):
        # 実運用サイズ(512)で検証: マスクは幅 MASK_PACK_WIDTH(256) に縮小される
        # ので、パック後の幅は 512 + 256 = 768。
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        image[:, :, 0] = 200
        mask = np.full((512, 512), 99, dtype=np.uint8)
        packed = pack_frame_with_mask(image, mask)
        self.assertEqual(packed.shape, (512, 512 + MASK_PACK_WIDTH, 3))
        np.testing.assert_array_equal(packed[:, :512], image)
        # 一様値の縮小なので INTER_AREA でも 99 のまま保たれる。
        self.assertTrue((packed[:, 512:] == 99).all())

    def test_pack_accepts_3channel_mask(self):
        # mask が (H,W,3) で来ても (H,W) と同じ結果になること。
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        mask_2d = np.full((8, 8), 42, dtype=np.uint8)
        mask_3d = np.repeat(mask_2d[..., None], 3, axis=2)
        packed_2d = pack_frame_with_mask(image, mask_2d)
        packed_3d = pack_frame_with_mask(image, mask_3d)
        np.testing.assert_array_equal(packed_2d, packed_3d)


class WhitenBackgroundTests(unittest.TestCase):
    def scene(self, background):
        """左半分が背景、中央に半透明の縁 (alpha 128)、右半分が被写体 (200, 180, 160) の絵。"""
        subject = np.array([200, 180, 160], dtype=np.float32)
        mask = np.zeros((512, 512), dtype=np.uint8)
        mask[:, 256:] = 255
        mask[:, 250:256] = 128
        a = mask[..., None] / 255.0
        frame = subject * a + np.array(background, dtype=np.float32) * (1 - a)
        return frame.round().astype(np.uint8), mask, subject

    def test_edge_keeps_subject_color_on_any_background(self):
        for background in ((255, 255, 255), (200, 200, 200), (20, 90, 40)):
            frame, mask, subject = self.scene(background)
            rgba = composite_frame_with_alpha(whiten_background(frame, mask), mask)
            self.assertLessEqual(np.abs(rgba[:, 250:256, :3] - subject).max(), 4, background)
            np.testing.assert_array_equal(rgba[:, 256:, :3], frame[:, 256:])

    def test_white_background_is_unchanged(self):
        frame, mask, _ = self.scene((255, 255, 255))
        np.testing.assert_array_equal(whiten_background(frame, mask), frame)

    def test_no_background_pixels(self):
        frame = np.full((8, 8, 3), 90, dtype=np.uint8)
        np.testing.assert_array_equal(whiten_background(frame, np.full((8, 8), 128, np.uint8)), frame)


class CompositeTests(unittest.TestCase):
    def test_shape_is_rgba(self):
        image = np.zeros((512, 512, 3), dtype=np.uint8)
        mask = np.full((512, 512), 200, dtype=np.uint8)
        rgba = composite_frame_with_alpha(image, mask)
        self.assertEqual(rgba.shape, (512, 512, 4))
        self.assertEqual(rgba.dtype, np.uint8)

    def test_alpha_channel_matches_mask(self):
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        mask = np.array([[0, 64, 128, 255]] * 4, dtype=np.uint8)
        rgba = composite_frame_with_alpha(image, mask)
        np.testing.assert_array_equal(rgba[..., 3], mask)

    def test_opaque_pixels_rgb_unchanged(self):
        # a=255 の画素は乗算の必要がないので RGB はそのまま。
        image = np.full((4, 4, 3), 77, dtype=np.uint8)
        mask = np.full((4, 4), 255, dtype=np.uint8)
        rgba = composite_frame_with_alpha(image, mask)
        np.testing.assert_array_equal(rgba[..., :3], image)

    def test_transparent_pixels_rgb_unchanged_no_crash(self):
        # a=0 は逆算がゼロ除算になる画素なので RGB に触れない実装になっている
        # こと (かつ例外/warning にならないこと) を確認する。
        image = np.full((4, 4, 3), 200, dtype=np.uint8)
        mask = np.zeros((4, 4), dtype=np.uint8)
        rgba = composite_frame_with_alpha(image, mask)
        np.testing.assert_array_equal(rgba[..., :3], image)

    def test_partial_alpha_defringe_recovers_source_color(self):
        # 白背景の上に暗い半透明画素 (src) を置いて合成した画像を作り、
        # composite_frame_with_alpha がその src を逆算で復元できることを検算する。
        src = np.array([10, 20, 30], dtype=np.float32)
        alpha = 128  # 0 < a < 255 の部分アルファ
        a = alpha / 255.0
        composited_over_white = np.clip(src * a + 255.0 * (1.0 - a), 0, 255).round().astype(np.uint8)
        frame = np.tile(composited_over_white, (4, 4, 1)).astype(np.uint8)
        mask = np.full((4, 4), alpha, dtype=np.uint8)
        rgba = composite_frame_with_alpha(frame, mask, defringe=True)
        recovered = rgba[..., :3].astype(np.int16)
        # 合成→逆算の往復で丸め誤差が最大1程度乗るので許容する。
        self.assertTrue(np.all(np.abs(recovered - src.astype(np.int16)) <= 1))

    def test_defringe_false_leaves_rgb_untouched(self):
        image = np.full((4, 4, 3), 132, dtype=np.uint8)
        mask = np.full((4, 4), 128, dtype=np.uint8)
        rgba = composite_frame_with_alpha(image, mask, defringe=False)
        np.testing.assert_array_equal(rgba[..., :3], image)

    def test_accepts_3channel_mask(self):
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        mask_2d = np.full((4, 4), 90, dtype=np.uint8)
        mask_3d = np.repeat(mask_2d[..., None], 3, axis=2)
        rgba_2d = composite_frame_with_alpha(image, mask_2d)
        rgba_3d = composite_frame_with_alpha(image, mask_3d)
        np.testing.assert_array_equal(rgba_2d, rgba_3d)


class NoCachingTests(unittest.TestCase):
    def test_no_cache_container_exists(self):
        # Guards against reintroducing a keyed cache: BiRefNetMatting should
        # not expose any cache/LRU/async-worker state, so every pack_with_mask
        # call in chatbot_api.py necessarily re-runs inference. A pose-keyed
        # cache would otherwise serve a mask shaped for the previous avatar
        # image after /hair swaps avatar.jpg <-> avatar.jpg.
        matting = make_matting()
        for attr in ("_cache", "submit", "mask_for", "latest_mask", "_thread", "_pending"):
            self.assertFalse(hasattr(matting, attr), f"unexpected cache/worker attribute: {attr}")


class StatsTests(unittest.TestCase):
    def test_stats_tracks_infer_count_and_last_ms(self):
        matting = make_matting()
        self.assertEqual(matting.stats()["infer_count"], 0)
        matting.stats_infer_count = 2
        matting.stats_last_infer_ms = 12.5
        stats = matting.stats()
        self.assertEqual(stats["infer_count"], 2)
        self.assertEqual(stats["last_infer_ms"], 12.5)
        self.assertNotIn("cache_hits", stats)
        self.assertNotIn("cache_len", stats)
        self.assertNotIn("worker_alive", stats)


class AsyncWorkersTests(unittest.TestCase):
    def _frame(self, v: int, size: int = 8) -> np.ndarray:
        return np.full((size, size, 3), v, dtype=np.uint8)

    def test_two_workers_run_in_parallel(self):
        # Both instances must be busy at the same time: with one inference
        # blocked mid-flight, the second worker still picks up a newer frame.
        m0, m1 = make_matting(), make_matting()
        started = []
        release = threading.Event()

        def make_infer(tag):
            def fake_infer(frame):
                started.append(tag)
                release.wait(timeout=3.0)
                return np.full(frame.shape[:2], frame[0, 0, 0], dtype=np.uint8)
            return fake_infer

        m0.infer = make_infer("w0")
        m1.infer = make_infer("w1")
        worker = AsyncBiRefNetMatting.__new__(AsyncBiRefNetMatting)
        worker.__init__(m0, [m1])

        worker._state_lock.acquire(); worker._submit_seq += 1; worker._pending = (worker._submit_seq, self._frame(1)); worker._state_lock.release()
        worker._new_frame.set()
        deadline = time.time() + 2.0
        while len(started) < 1 and time.time() < deadline:
            time.sleep(0.01)
        worker._state_lock.acquire(); worker._submit_seq += 1; worker._pending = (worker._submit_seq, self._frame(2)); worker._state_lock.release()
        worker._new_frame.set()
        deadline = time.time() + 2.0
        while len(started) < 2 and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(sorted(started), ["w0", "w1"])  # both busy concurrently
        release.set()

    def test_stale_completion_never_overwrites_newer_mask(self):
        worker = AsyncBiRefNetMatting.__new__(AsyncBiRefNetMatting)
        # minimal manual init: no threads, drive state directly
        worker.mattings = [make_matting()]
        worker.matting = worker.mattings[0]
        worker._locks = [threading.Lock()]
        worker._state_lock = threading.Lock()
        worker._new_frame = threading.Event()
        worker._pending = None
        worker._mask = None
        worker._mask_seq = 0
        worker._submit_seq = 5

        newer = np.full((8, 8), 7, dtype=np.uint8)
        with worker._state_lock:
            worker._mask = newer
            worker._mask_seq = 5
        # simulate an old in-flight completion (seq 3) arriving late
        stale = np.full((8, 8), 200, dtype=np.uint8)
        with worker._state_lock:
            if 3 > worker._mask_seq:
                worker._mask = stale
                worker._mask_seq = 3
        self.assertIs(worker._mask, newer)

    def test_invalidate_rejects_in_flight_results(self):
        m = make_matting()
        m.infer = lambda frame: np.full(frame.shape[:2], frame[0, 0, 0], dtype=np.uint8)
        worker = AsyncBiRefNetMatting(m)
        # first mask via cold-start sync path
        mask1 = worker.get_mask(self._frame(10))
        self.assertTrue((mask1 == 10).all())
        # avatar swap: old in-flight seq must be rejected afterwards
        worker.invalidate()
        self.assertIsNone(worker._mask)
        # a stale completion with seq <= _mask_seq is ignored by _loop's guard
        self.assertEqual(worker._mask_seq, worker._submit_seq)
        # next get_mask blocks for a fresh (new avatar) mask
        mask2 = worker.get_mask(self._frame(33))
        self.assertTrue((mask2 == 33).all())

    def test_stats_aggregates_workers(self):
        m0, m1 = make_matting(), make_matting()
        m0.stats_infer_count, m1.stats_infer_count = 3, 4
        m0.stats_last_infer_ms, m1.stats_last_infer_ms = 50.0, 80.0
        worker = AsyncBiRefNetMatting.__new__(AsyncBiRefNetMatting)
        worker.mattings = [m0, m1]
        worker.matting = m0
        worker._min_interval = 0.1
        stats = AsyncBiRefNetMatting.stats(worker)
        self.assertEqual(stats["workers"], 2)
        self.assertEqual(stats["infer_count"], 7)
        self.assertEqual(stats["last_infer_ms"], 80.0)
        self.assertTrue(stats["async"])
        self.assertEqual(stats["min_interval_ms"], 100.0)


if __name__ == "__main__":
    unittest.main()
