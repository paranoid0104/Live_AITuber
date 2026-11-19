# -*- coding: utf-8 -*-
"""test_u2netp_matting.py -- u2netp 毎フレームTensorRTマッティングのテスト。

GPU/エンジン非依存のテスト (常時走る) と、実エンジンがある環境でのみ走る統合
テスト (unittest.skipUnless) に分かれる。birefnet_matting のテスト流儀
(unittest, 直接実行) に合わせる。

実行: python tests/test_u2netp_matting.py
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from u2netp_matting import (  # noqa: E402
    DEFAULT_ENGINE_PATH,
    ENCLOSED_DOUBT,
    GUIDED_EPS,
    GUIDED_RADIUS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INPUT_SIZE,
    MAX_ENCLOSED,
    OPAQUE_BELOW,
    WHITE_AT,
    U2NetPMatting,
    apply_white_prior,
)


class ConstantsTests(unittest.TestCase):
    def test_default_engine_path_is_fp32_under_models_u2net(self):
        # fp16 エンジンは数値破綻 (出力が[0,1]でなく約+-512) するので、既定は
        # 必ず fp32 エンジンを指すこと。
        self.assertEqual(DEFAULT_ENGINE_PATH.name, "u2netp_fp32_sm120.engine")
        self.assertEqual(DEFAULT_ENGINE_PATH.parent.name, "u2net")
        self.assertEqual(DEFAULT_ENGINE_PATH.parent.parent.name, "models")

    def test_input_size_is_320(self):
        self.assertEqual(INPUT_SIZE, 320)

    def test_imagenet_normalization_constants(self):
        self.assertEqual(IMAGENET_MEAN, (0.485, 0.456, 0.406))
        self.assertEqual(IMAGENET_STD, (0.229, 0.224, 0.225))


class MissingEngineTests(unittest.TestCase):
    def test_missing_engine_raises_file_not_found(self):
        bogus = Path(__file__).resolve().parent / "no_such_engine_file.engine"
        self.assertFalse(bogus.exists())
        with self.assertRaises(FileNotFoundError):
            U2NetPMatting(engine_path=bogus)


def make_matting(**overrides) -> U2NetPMatting:
    """_load_engine (TensorRT/CUDA) を通さずに U2NetPMatting を組み立てる。
    birefnet_matting テストの make_matting(autoload=False) 相当。"""
    matting = U2NetPMatting.__new__(U2NetPMatting)
    matting.device = overrides.get("device", "cuda:0")
    matting.engine_path = overrides.get("engine_path", DEFAULT_ENGINE_PATH)
    matting.input_size = overrides.get("input_size", INPUT_SIZE)
    matting.enabled = overrides.get("enabled", True)
    matting.stats_infer_count = overrides.get("stats_infer_count", 0)
    matting.stats_last_infer_ms = overrides.get("stats_last_infer_ms", 0.0)
    matting.guided = overrides.get("guided", True)
    matting.guided_radius = overrides.get("guided_radius", GUIDED_RADIUS)
    matting.guided_eps = overrides.get("guided_eps", GUIDED_EPS)
    matting.white_prior = overrides.get("white_prior", True)
    matting.opaque_below = overrides.get("opaque_below", OPAQUE_BELOW)
    matting.white_at = overrides.get("white_at", WHITE_AT)
    matting.max_enclosed = overrides.get("max_enclosed", MAX_ENCLOSED)
    matting.enclosed_doubt = overrides.get("enclosed_doubt", ENCLOSED_DOUBT)
    matting._runner = None
    matting._mean = None
    matting._std = None
    return matting


class StatsTests(unittest.TestCase):
    def test_stats_shape_matches_birefnet_style(self):
        matting = make_matting()
        stats = matting.stats()
        for key in ("enabled", "backend", "device", "engine", "input_size", "infer_count", "last_infer_ms"):
            self.assertIn(key, stats)
        self.assertEqual(stats["backend"], "u2netp_trt")
        self.assertEqual(stats["input_size"], INPUT_SIZE)
        self.assertEqual(stats["infer_count"], 0)

    def test_stats_tracks_infer_count_and_last_ms(self):
        matting = make_matting(stats_infer_count=3, stats_last_infer_ms=5.001)
        stats = matting.stats()
        self.assertEqual(stats["infer_count"], 3)
        self.assertEqual(stats["last_infer_ms"], 5.0)  # round(..., 2) の丸め確認

    def test_stats_reflects_enabled_toggle(self):
        matting = make_matting(enabled=False)
        self.assertFalse(matting.stats()["enabled"])
        matting.enabled = True
        self.assertTrue(matting.stats()["enabled"])

    def test_stats_engine_is_a_path_string(self):
        matting = make_matting(engine_path=DEFAULT_ENGINE_PATH)
        self.assertEqual(matting.stats()["engine"], str(DEFAULT_ENGINE_PATH))


@unittest.skipUnless(DEFAULT_ENGINE_PATH.exists(), "requires the real u2netp TensorRT engine + GPU")
class RealEngineIntegrationTests(unittest.TestCase):
    """実TensorRTエンジン/GPUがある環境でのみ走る疎通テスト。"""

    @classmethod
    def setUpClass(cls):
        cls.matting = U2NetPMatting()

    def _frame(self, size: int = 512) -> np.ndarray:
        rng = np.random.default_rng(0)
        return rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)

    def test_infer_returns_512_uint8_mask(self):
        mask = self.matting.infer(self._frame())
        self.assertEqual(mask.shape, (512, 512))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertGreaterEqual(int(mask.min()), 0)
        self.assertLessEqual(int(mask.max()), 255)

    def test_infer_output_matches_arbitrary_frame_size(self):
        # 320(モデル入力)と異なる解像度でもフレームサイズに揃って返ること
        # (BiRefNetMatting.infer() と同じ契約: 常にフレームサイズで返す)。
        mask = self.matting.infer(self._frame(400))
        self.assertEqual(mask.shape, (400, 400))

    def test_warm_then_infer_increments_stats(self):
        matting = U2NetPMatting()
        before = matting.stats()["infer_count"]
        matting.warm(self._frame())
        after_warm = matting.stats()["infer_count"]
        self.assertEqual(after_warm, before + 1)
        matting.infer(self._frame())
        self.assertEqual(matting.stats()["infer_count"], after_warm + 1)
        self.assertGreaterEqual(matting.stats()["last_infer_ms"], 0.0)


class WhitePriorTests(unittest.TestCase):
    """apply_white_prior は純関数なので GPU もエンジンも要らない。"""

    @staticmethod
    def scene():
        """白背景 + 暗い被写体 + 被写体に囲まれた白島 + 縁に接する白の帯。"""
        frame = np.full((64, 64, 3), 255, np.uint8)
        frame[10:54, 10:54] = 40          # 暗い被写体
        frame[26:34, 26:34] = 255         # 内部に閉じ込められた白 (髪の隙間相当)
        alpha = np.zeros((64, 64), np.float32)
        alpha[10:54, 10:54] = 0.7         # 被写体が中途半端に透けている
        alpha[26:34, 26:34] = 0.9         # 隙間をモデルが埋めてしまっている
        return frame, alpha

    def test_dark_content_is_pinned_opaque(self):
        frame, alpha = self.scene()
        out = apply_white_prior(frame, alpha)
        self.assertEqual(out[15, 15], 1.0)

    def test_enclosed_white_island_is_cut(self):
        frame, alpha = self.scene()
        out = apply_white_prior(frame, alpha)
        self.assertEqual(out[30, 30], 0.0)

    def test_outer_white_is_left_to_the_model(self):
        frame, alpha = self.scene()
        alpha[0:5, 0:5] = 0.4             # 外周の白: モデルの値がそのまま残るべき
        out = apply_white_prior(frame, alpha)
        self.assertAlmostEqual(float(out[2, 2]), 0.4, places=5)

    def test_confident_island_survives(self):
        """モデルが被写体だと確信している白島 (白い襟) は切らない。"""
        frame, alpha = self.scene()
        alpha[26:34, 26:34] = 1.0
        out = apply_white_prior(frame, alpha)
        self.assertEqual(out[30, 30], 1.0)

    def test_large_island_survives(self):
        """面積が閾値を超える白島も被写体扱いで残す。"""
        frame, alpha = self.scene()
        out = apply_white_prior(frame, alpha, max_enclosed=10)
        self.assertEqual(out[30, 30], 0.9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
