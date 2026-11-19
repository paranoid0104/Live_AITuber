"""Characterization tests for the direct per-keypoint mouth offset params
(yp{N}_{axis}) added to LivePortraitInferencer.apply_kp_offsets.
"""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.live_portrait.live_portrait_inferencer import LivePortraitInferencer


class KpOffsetsTests(unittest.TestCase):
    def test_applies_scaled_offsets_to_named_axes_only(self):
        x = torch.zeros((1, 21, 3))
        LivePortraitInferencer.apply_kp_offsets(x, {"yp7_Y": 10, "yp19_Z": -5})

        expected = torch.zeros((1, 21, 3))
        expected[0, 7, 1] = 0.01
        expected[0, 19, 2] = -0.005
        self.assertTrue(torch.allclose(x, expected, atol=1e-9))

    def test_none_and_empty_offsets_are_noop(self):
        x = torch.zeros((1, 21, 3))
        LivePortraitInferencer.apply_kp_offsets(x, None)
        LivePortraitInferencer.apply_kp_offsets(x, {})
        self.assertTrue(torch.equal(x, torch.zeros((1, 21, 3))))

    def test_unknown_key_ignored(self):
        x = torch.zeros((1, 21, 3))
        LivePortraitInferencer.apply_kp_offsets(x, {"not_a_real_param": 999})
        self.assertTrue(torch.equal(x, torch.zeros((1, 21, 3))))


if __name__ == "__main__":
    unittest.main()
