# -*- coding: utf-8 -*-
"""test_async_matting.py — AsyncBiRefNetMatting (非同期マスクワーカー) のテスト。

ワーカーが最新フレームのみ処理する (中間フレームはスキップ)、get_mask が
ブロックしない (コールドスタート以外)、invalidate 後は必ず新鮮なマスクを
同期取得する、を fake matting 注入で検証する (2026-07-13)。

実行: python tests/test_async_matting.py
"""

import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from birefnet_matting import AsyncBiRefNetMatting  # noqa: E402


class FakeMatting:
    def __init__(self, delay_s: float = 0.0):
        self.enabled = True
        self.delay_s = delay_s
        self.infer_count = 0
        # AsyncBiRefNetMatting.stats() が直接参照する本体側の統計属性
        self.stats_infer_count = 0
        self.stats_last_infer_ms = 0.0
        self._lock = threading.Lock()

    def infer(self, frame: np.ndarray) -> np.ndarray:
        with self._lock:
            self.infer_count += 1
            self.stats_infer_count = self.infer_count
            count = self.infer_count
        if self.delay_s:
            time.sleep(self.delay_s)
        # マスク値に「どのフレームから作られたか」(左上画素) を埋めて追跡する
        return np.full(frame.shape[:2], frame[0, 0, 0], dtype=np.uint8)

    def stats(self) -> dict:
        return {"infer_count": self.infer_count}


def frame(tag: int, size: int = 8) -> np.ndarray:
    return np.full((size, size, 3), tag, dtype=np.uint8)


def wait_until(predicate, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


class TestAsyncMatting(unittest.TestCase):
    def test_cold_start_blocks_and_matches_frame(self):
        worker = AsyncBiRefNetMatting(FakeMatting())
        mask = worker.get_mask(frame(7))
        self.assertEqual(mask[0, 0], 7)

    def test_warm_path_returns_immediately_with_latest_mask(self):
        fake = FakeMatting(delay_s=0.15)
        worker = AsyncBiRefNetMatting(fake)
        worker.get_mask(frame(1))  # cold start (sync)
        start = time.perf_counter()
        mask = worker.get_mask(frame(2))
        elapsed = time.perf_counter() - start
        self.assertLess(elapsed, 0.05)  # ブロックしない
        self.assertEqual(mask[0, 0], 1)  # 直近完成分 (frame1 由来) を即返す

    def test_worker_catches_up_to_newest_frame(self):
        fake = FakeMatting(delay_s=0.05)
        worker = AsyncBiRefNetMatting(fake)
        worker.get_mask(frame(1))
        for tag in range(2, 12):
            worker.get_mask(frame(tag))
            time.sleep(0.005)
        self.assertTrue(wait_until(lambda: worker._mask is not None and worker._mask[0, 0] == 11))
        # 10 フレーム送っても推論は最新優先で大幅に間引かれる
        self.assertLess(fake.infer_count, 8)

    def test_invalidate_forces_fresh_sync_mask(self):
        worker = AsyncBiRefNetMatting(FakeMatting())
        worker.get_mask(frame(1))
        worker.invalidate()
        mask = worker.get_mask(frame(9))
        self.assertEqual(mask[0, 0], 9)

    def test_shape_change_forces_fresh_sync_mask(self):
        worker = AsyncBiRefNetMatting(FakeMatting())
        worker.get_mask(frame(1, size=8))
        mask = worker.get_mask(frame(5, size=16))
        self.assertEqual(mask.shape, (16, 16))
        self.assertEqual(mask[0, 0], 5)

    def test_infers_only_on_worker_threads(self):
        # cudnn.benchmark の計測はスレッドごとなので、描画スレッドで推論すると顔が数十秒止まる。
        names = []

        class Recording(FakeMatting):
            def infer(self, frame):
                names.append(threading.current_thread().name)
                return super().infer(frame)

        worker = AsyncBiRefNetMatting(Recording(), [Recording()], warm_frame=frame(1))
        self.assertEqual(sorted(names), ["birefnet-async-0", "birefnet-async-1"])
        self.assertEqual(worker.get_mask(frame(3))[0, 0], 3)
        worker.invalidate()
        self.assertEqual(worker.get_mask(frame(4))[0, 0], 4)
        self.assertNotIn(threading.current_thread().name, names)

    def test_failed_inference_returns_none(self):
        class Failing(FakeMatting):
            def infer(self, frame):
                raise RuntimeError("out of memory")

        self.assertIsNone(AsyncBiRefNetMatting(Failing()).get_mask(frame(1)))
        with self.assertRaises(RuntimeError):
            AsyncBiRefNetMatting(Failing(), warm_frame=frame(1))

    def test_stats_reports_async(self):
        worker = AsyncBiRefNetMatting(FakeMatting())
        self.assertTrue(worker.stats()["async"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
