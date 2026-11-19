"""face_actions.action_params (顔アクションの一過性パラメータモーション) のテスト。

action_wink が 0→peak→0 (FACE_ACTIONS の duration 秒) の対称カーブを描くこと、区間外・未定義 action で
安全に {} を返すことを検証する。face_actions は pose_math 以外に依存しない
純関数モジュールなので、重い chatbot_api は import しない。
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import face_actions as fa

# 秒数・ピークは調整ノブなのでテストに直書きしない (値を変えてもテストを直さなくて済むように)。
WINK = fa.FACE_ACTIONS["action_wink"]
D = fa.action_duration("action_wink")  # 全体の長さ (duration + hold)
PEAK = WINK["peak"]


class ActionParamsTests(unittest.TestCase):
    def test_wink_starts_at_zero(self):
        self.assertAlmostEqual(fa.action_params("action_wink", 0.0)["wink"], 0.0)

    def test_wink_peaks_at_midpoint(self):
        self.assertAlmostEqual(fa.action_params("action_wink", D / 2)["wink"], PEAK)

    def test_wink_ends_at_zero(self):
        self.assertAlmostEqual(fa.action_params("action_wink", D)["wink"], 0.0)

    def test_wink_monotonic_rise_then_fall_within_range(self):
        half = D / 2
        rising = [fa.action_params("action_wink", half * i / 10)["wink"] for i in range(11)]  # 0..D/2
        falling = [fa.action_params("action_wink", half + half * i / 10)["wink"] for i in range(11)]  # D/2..D
        for value in rising + falling:
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, PEAK)
        for prev, cur in zip(rising, rising[1:]):
            self.assertLessEqual(prev, cur + 1e-9)
        for prev, cur in zip(falling, falling[1:]):
            self.assertGreaterEqual(prev, cur - 1e-9)

    def test_wink_holds_peak_for_hold_seconds(self):
        ramp, hold = WINK["duration"] / 2, WINK.get("hold", 0.0)
        for t in (ramp, ramp + hold / 2, ramp + hold):
            self.assertAlmostEqual(fa.action_params("action_wink", t)["wink"], PEAK)
        self.assertLess(fa.action_params("action_wink", ramp * 0.9)["wink"], PEAK)
        self.assertLess(fa.action_params("action_wink", ramp + hold + ramp * 0.1)["wink"], PEAK)

    def test_returns_only_wink_key(self):
        self.assertEqual(set(fa.action_params("action_wink", D * 0.3).keys()), {"wink"})

    def test_out_of_range_time_returns_empty(self):
        self.assertEqual(fa.action_params("action_wink", -0.1), {})
        self.assertEqual(fa.action_params("action_wink", D + 0.01), {})

    def test_none_or_unknown_action_returns_empty(self):
        self.assertEqual(fa.action_params(None, D / 2), {})
        self.assertEqual(fa.action_params("action_unknown", D / 2), {})
        self.assertEqual(fa.action_params("", D / 2), {})


if __name__ == "__main__":
    unittest.main()
