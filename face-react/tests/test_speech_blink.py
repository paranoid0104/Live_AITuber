import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chatbot_api as c
import face_idle_engine as fie


class IdleEmotionOverride:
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


class SpeechBlinkTests(unittest.TestCase):
    def test_speech_ready_base_pose_uses_emotion_blink_baseline(self):
        with IdleEmotionOverride("idle_fear"):
            ready = c.speech_ready_base_pose(base_t=0.8)
            prepare = c.speech_prepare_pose_params(t=0.0, base_t=0.8)

        self.assertEqual(ready["blink"], -4.0)
        self.assertEqual(prepare["blink"], -4.0)

    def test_speech_pose_uses_emotion_blink_baseline_between_blinks(self):
        # anticipation は normal と同一ポーズ (blink=0.0) になったため、
        # blink 基準が非ゼロの sadness で検証する。
        with IdleEmotionOverride("idle_sadness"):
            pose = c.speech_pose_params(t=0.1, base_t=0.0)

        self.assertEqual(pose["blink"], -3.0)

    def test_speech_pose_can_use_session_idle_emotion_snapshot(self):
        with IdleEmotionOverride("idle_normal"):
            pose = c.speech_pose_params(t=0.1, base_t=0.0, idle_emotion_mode="idle_sadness")

        self.assertEqual(pose["blink"], -3.0)

    def test_speech_pitch_adds_lipsync_motion_to_idle_pitch(self):
        # base_t=0.0 なので blend_sec=SPEECH_POSE_BLEND_SECONDS (>0.1) の途中 (t=0.1) は
        # live→ready ブレンドの途中だが、motion=None (=ZERO_ENGINE_MOTION) では live と
        # ready の回転が一致する (どちらも idle_fear の静的基準ポーズ) ため base=ready になる。
        # roll が非ゼロ (head_motion、音声 RMS エンベロープ駆動の頷き) になったため、
        # モーション合成はクォータニオン合成のオイラー分解で行う (単純加算だと交差項の分だけずれる)。
        head_motion = {"rotate_pitch": 1.8, "rotate_yaw": -0.6, "rotate_roll": 0.4}
        with IdleEmotionOverride("idle_fear"):
            ready = c.speech_ready_base_pose(base_t=0.0)
            pose = c.speech_pose_params(t=0.1, base_t=0.0, head_motion=head_motion)

        motion_alpha = c.smoothstep(0.1 / 0.2)
        motion_delta = {
            "rotate_pitch": head_motion["rotate_pitch"] * motion_alpha,
            "rotate_yaw": head_motion["rotate_yaw"] * motion_alpha,
            "rotate_roll": head_motion["rotate_roll"] * motion_alpha,
        }
        expected = c.apply_quat_to_params(
            {}, c.quat_multiply(c.params_to_quat(ready), c.params_to_quat(motion_delta))
        )
        self.assertAlmostEqual(ready["rotate_pitch"], -2.0)
        self.assertAlmostEqual(pose["rotate_pitch"], expected["rotate_pitch"], places=4)

    def test_speech_eyebrow_follows_blink_value(self):
        with IdleEmotionOverride("idle_disgust"):
            ready = c.speech_ready_base_pose(base_t=0.0)
            prepare = c.speech_prepare_pose_params(t=0.0, base_t=0.0)
        pose = c.speech_pose_params(t=0.1, base_t=0.0)

        self.assertEqual(ready["blink"], -1.5)
        self.assertAlmostEqual(ready["eyebrow"], -0.3)
        self.assertAlmostEqual(prepare["eyebrow"], prepare["blink"] * 0.2)
        self.assertAlmostEqual(pose["eyebrow"], pose["blink"] * 0.2)

    def test_speech_full_blink_lowers_eyebrow_by_twenty_percent(self):
        # 満瞬目イベントは face_idle_engine の L4 から motion["blink"] として届く。
        # ここでは合成ロジック (min(base, motion) からの eyebrow 追従) を検証する。
        with IdleEmotionOverride("idle_fear"):
            pose = c.speech_pose_params(t=0.55, base_t=0.0, motion=make_motion(blink=-20.0))

        self.assertLessEqual(pose["blink"], -19.0)
        self.assertLessEqual(pose["eyebrow"], -3.8)

    def test_speech_full_blink_overrides_emotion_blink_baseline(self):
        with IdleEmotionOverride("idle_fear"):
            pose = c.speech_pose_params(t=0.55, base_t=0.0, motion=make_motion(blink=-20.0))

        self.assertLessEqual(pose["blink"], -19.0)

    def test_speech_pose_without_motion_keeps_emotion_baseline_only(self):
        # motion 省略時 (motion=None) は静的なまぶた基準値のみで、
        # エンジン由来の満瞬目イベントは発生しない (呼び出し側が明示的に渡す必要がある)。
        with IdleEmotionOverride("idle_joy"):
            pose = c.speech_pose_params(t=1.2, base_t=0.0)

        self.assertEqual(pose["blink"], 0.0)

    def test_speech_pose_pupil_adds_engine_gaze_delta_on_top_of_base(self):
        with IdleEmotionOverride("idle_disgust"):
            pose = c.speech_pose_params(t=0.1, base_t=0.0, motion=make_motion(pupil_x=0.2, pupil_y=-0.1))

        # disgust の静的基準は pupil_x=5.0 / pupil_y=-5.0
        self.assertAlmostEqual(pose["pupil_x"], 5.2)
        self.assertAlmostEqual(pose["pupil_y"], -5.1)

    def test_engine_driven_speech_blinks_are_visible_under_sparse_frame_sampling(self):
        # face_idle_engine を実ティックさせ、0.2s 間隔の粗いサンプリングでも
        # 満瞬目 (blink <= -8) が少なくとも1回は観測できることを確認する
        # (旧 speech_blink_value の「スパースサンプリングでも見える」意図を
        # face_idle_engine ベースの新構成で再現したもの)。
        engine = fie.FaceIdleEngine(rng=random.Random(0))
        engine.set_emotion("fear")
        dt = 1.0 / 20.0
        sample_interval = 0.2
        next_sample = 0.0
        sampled_blink_values = []
        t = 0.0
        with IdleEmotionOverride("idle_fear"):
            while t < 8.0:
                motion = engine.tick(dt)
                if t + 1e-9 >= next_sample:
                    pose = c.speech_pose_params(t=t, base_t=0.0, motion=motion)
                    sampled_blink_values.append(pose["blink"])
                    next_sample += sample_interval
                t += dt

        self.assertTrue(
            any(value <= -8.0 for value in sampled_blink_values),
            msg=f"no visible blink sampled: {sampled_blink_values}",
        )


if __name__ == "__main__":
    unittest.main()
