# -*- coding: utf-8 -*-
"""test_parse_output_gpu.py — parse_output の GPU 経路と CPU 経路の等価性テスト。

parse_output は CUDA テンソルなら GPU 上で clamp/×255/uint8 化してから転送する
(2026-07-13 高速化)。従来の numpy 経路 (transpose→clip→×255→astype) と出力が
ビット一致することを、範囲外値 (負・>1) を含む乱数テンソルで検証する。

実行: python tests/test_parse_output_gpu.py  (CUDA が無い環境ではスキップ)
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from modules.live_portrait.live_portrait_wrapper import LivePortraitWrapper  # noqa: E402


def reference_parse(out: torch.Tensor) -> np.ndarray:
    ref = np.transpose(out.data.cpu().numpy(), [0, 2, 3, 1])
    ref = np.clip(ref, 0, 1)
    return np.clip(ref * 255, 0, 255).astype(np.uint8)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
class TestParseOutputGpu(unittest.TestCase):
    def _assert_match(self, tensor_cpu: torch.Tensor):
        expected = reference_parse(tensor_cpu)
        actual = LivePortraitWrapper.parse_output(None, tensor_cpu.cuda())
        self.assertEqual(actual.dtype, np.uint8)
        self.assertEqual(actual.shape, expected.shape)
        np.testing.assert_array_equal(actual, expected)

    def test_random_including_out_of_range(self):
        torch.manual_seed(7)
        # -0.5〜1.5: clamp 両側とも踏む
        self._assert_match(torch.rand(1, 3, 64, 64) * 2.0 - 0.5)

    def test_normal_range(self):
        torch.manual_seed(8)
        self._assert_match(torch.rand(1, 3, 512, 512))

    def test_exact_boundaries(self):
        t = torch.tensor([0.0, 1.0, 0.5, 0.999, -1.0, 2.0]).reshape(1, 1, 2, 3).repeat(1, 3, 1, 1)
        self._assert_match(t)

    def test_cpu_tensor_uses_original_path(self):
        torch.manual_seed(9)
        t = torch.rand(1, 3, 16, 16)
        out = LivePortraitWrapper.parse_output(None, t)
        np.testing.assert_array_equal(out, reference_parse(t))


if __name__ == "__main__":
    unittest.main(verbosity=2)
