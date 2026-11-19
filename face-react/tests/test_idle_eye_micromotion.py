import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chatbot_api as c


class IdleEmotionOverride:
    """テスト内で c.IDLE_EMOTION_OVERRIDE を一時的に切り替えるコンテキストマネージャ。"""

    def __init__(self, mode: str):
        self.mode = mode
        self.previous = c.IDLE_EMOTION_OVERRIDE

    def __enter__(self):
        c.IDLE_EMOTION_OVERRIDE = self.mode

    def __exit__(self, exc_type, exc, tb):
        c.IDLE_EMOTION_OVERRIDE = self.previous


def make_motion(**overrides) -> dict:
    motion = dict(c.ZERO_ENGINE_MOTION)
    motion.update(overrides)
    return motion


class IdleNormalParamsMotionCompositionTests(unittest.TestCase):
    """idle_normal_params が「静的基準ポーズ (EMOTION_BASE_POSE) + エンジン動的デルタ (motion)」
    を正しく加算合成することを検証する (face_idle_engine 移行後の新仕様)。"""

    def test_zero_motion_yields_pure_static_base_pose(self):
        with IdleEmotionOverride("idle_normal"):
            params = c.idle_normal_params(0.0)

        self.assertEqual(params["rotate_pitch"], c.IDLE_NORMAL_ROTATE_PITCH)
        self.assertEqual(params["rotate_yaw"], 0.0)
        self.assertEqual(params["blink"], 0.0)
        self.assertEqual(params["pupil_x"], 0.0)
        self.assertEqual(params["pupil_y"], 0.0)

    def test_motion_pupil_delta_is_added_to_static_base(self):
        with IdleEmotionOverride("idle_normal"):
            params = c.idle_normal_params(0.0, motion=make_motion(pupil_x=0.4, pupil_y=-0.2))

        self.assertAlmostEqual(params["pupil_x"], 0.4)
        self.assertAlmostEqual(params["pupil_y"], -0.2)

    def test_motion_pupil_delta_adds_onto_sideways_emotion_pupil_offset(self):
        with IdleEmotionOverride("idle_disgust"):
            params = c.idle_normal_params(0.0, motion=make_motion(pupil_x=0.1, pupil_y=-0.1))

        # disgust の静的基準は pupil_x=5.0 / pupil_y=-5.0
        self.assertAlmostEqual(params["pupil_x"], 5.1)
        self.assertAlmostEqual(params["pupil_y"], -5.1)

    def test_motion_blink_delta_closes_from_emotion_blink_baseline(self):
        with IdleEmotionOverride("idle_sadness"):
            params = c.idle_normal_params(0.0, motion=make_motion(blink=-4.0))

        # sadness の静的基準 blink=-3.0 に、エンジンの瞬目デルタ -4.0 が加算される。
        self.assertAlmostEqual(params["blink"], -7.0)

    def test_motion_eyebrow_and_smile_deltas_are_added(self):
        with IdleEmotionOverride("idle_fear"):
            params = c.idle_normal_params(0.0, motion=make_motion(eyebrow_delta=1.5, smile_delta=0.05))

        self.assertAlmostEqual(params["eyebrow"], 0.0 + 1.5)
        self.assertAlmostEqual(params["smile"], -0.33 + 0.05)

    def test_final_pose_is_clamped_to_safety_limits(self):
        with IdleEmotionOverride("idle_disgust"):
            params = c.idle_normal_params(0.0, motion=make_motion(pupil_x=50.0, pupil_y=-50.0, blink=-50.0))

        self.assertLessEqual(params["pupil_x"], 6.0)
        self.assertGreaterEqual(params["pupil_y"], -6.0)
        self.assertGreaterEqual(params["blink"], -20.0)

    def test_no_motion_defaults_to_zero_engine_motion(self):
        # motion=None (省略時) は静的ポーズのみになり、決定論的に呼び出せる。
        with IdleEmotionOverride("idle_normal"):
            a = c.idle_normal_params(1.23)
            b = c.idle_normal_params(1.23)
        self.assertEqual(a, b)


class BasePoseForIdleEmotionTests(unittest.TestCase):
    def test_returns_normal_base_pose_when_no_emotion_active(self):
        with IdleEmotionOverride("idle_normal"):
            base = c.base_pose_for_idle_emotion()
        self.assertEqual(base, c.EMOTION_BASE_POSE["normal"])

    def test_returns_emotion_base_pose_for_explicit_mode(self):
        with IdleEmotionOverride("idle_normal"):
            base = c.base_pose_for_idle_emotion("idle_fear")
        self.assertEqual(base, c.EMOTION_BASE_POSE["fear"])


class EmotionIdleBlinkBaselineTests(unittest.TestCase):
    def test_matches_emotion_base_pose_blink(self):
        with IdleEmotionOverride("idle_normal"):
            self.assertEqual(c.emotion_idle_blink_baseline("idle_sadness"), -3.0)
            # anticipation は normal と同一ポーズ (2026-08-25 運用判断) なので 0.0。
            self.assertEqual(c.emotion_idle_blink_baseline("idle_anticipation"), 0.0)
            self.assertEqual(c.emotion_idle_blink_baseline("idle_normal"), 0.0)


if __name__ == "__main__":
    unittest.main()
