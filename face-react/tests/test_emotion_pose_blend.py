"""感情基準ポーズ (EMOTION_BASE_POSE) の切替を時間ブレンドする EmotionPoseBlender と、
idle_normal_params / speech_pose_params 等への base_pose 引数配線のテスト。

背景: 発話は文ごとに set_speech_emotion_override で感情が瞬時に切り替わるため、
直前の idle フレームと発話1フレーム目の間で基準ポーズ差が1フレームで跳んでいた
(特に pupil_x はエンジンのブレンド対象外のため目立つ)。EmotionPoseBlender.tick() が
返す「ブレンド中の基準ポーズ」を base_pose として各ポーズ関数に渡すことで、
感情切替そのものを時間補間して解消する。

tests/test_speech_pose_blend.py / tests/test_idle_return_blend.py と同じ流儀
(sys.path 挿入 / unittest / フェイク時計で time 依存を排除) を踏襲する。
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chatbot_api as c


class FakeClock:
    """EmotionPoseBlender の now_fn に注入する可変フェイク時計。

    呼び出す度に現在の .now を返す。tests/test_idle_return_blend.py が
    time.monotonic をパッチする流儀と同じ目的 (壁時計に依存せず経過時間を
    決定論的に制御する) を、注入可能な now_fn 経由で実現する。
    """

    def __init__(self, start: float = 0.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


def make_motion(**overrides) -> dict:
    motion = dict(c.ZERO_ENGINE_MOTION)
    motion.update(overrides)
    return motion


class EmotionPoseBlenderTests(unittest.TestCase):
    """EmotionPoseBlender.tick() 単体のブレンド挙動。"""

    def test_first_tick_matches_target_with_no_blend(self):
        # 初回呼び出しはブレンドなしで target と一致する。
        clock = FakeClock(0.0)
        blender = c.EmotionPoseBlender(now_fn=clock)

        result = blender.tick(("joy", 1.0), 0.4)

        self.assertEqual(result, c.EMOTION_BASE_POSE["joy"])

        # 返す dict は毎回新規 (呼び出し側が結果を書き換えても EMOTION_BASE_POSE の
        # カタログや内部状態を汚染しない)。
        original_pitch = c.EMOTION_BASE_POSE["joy"]["rotate_pitch"]
        result["rotate_pitch"] = 999.0
        self.assertEqual(c.EMOTION_BASE_POSE["joy"]["rotate_pitch"], original_pitch)
        again = blender.tick(("joy", 1.0), 0.4)
        self.assertEqual(again["rotate_pitch"], original_pitch)

    def test_key_change_blends_from_old_pose_to_new_pose_over_time(self):
        # キー切替後、経過0で旧ポーズ、blend_sec/2 で smoothstep(0.5)=0.5 の中間値、
        # blend_sec 経過で新ポーズに一致する。
        clock = FakeClock(0.0)
        blender = c.EmotionPoseBlender(now_fn=clock)
        blend_sec = 0.4
        old_target = c.EMOTION_BASE_POSE["anger"]
        new_target = c.EMOTION_BASE_POSE["disgust"]

        blender.tick(("anger", 1.0), blend_sec)  # 初回: anger に確定 (ブレンドなし)

        at_zero = blender.tick(("disgust", 1.0), blend_sec)  # 同時刻でキー切替
        for key in c._BASE_POSE_KEYS:
            self.assertAlmostEqual(at_zero[key], old_target[key], places=6, msg=key)

        clock.now = blend_sec * 0.5
        at_mid = blender.tick(("disgust", 1.0), blend_sec)
        for key in c._BASE_POSE_KEYS:
            expected_mid = (old_target[key] + new_target[key]) / 2.0
            self.assertAlmostEqual(at_mid[key], expected_mid, places=6, msg=key)

        clock.now = blend_sec
        at_end = blender.tick(("disgust", 1.0), blend_sec)
        for key in c._BASE_POSE_KEYS:
            self.assertAlmostEqual(at_end[key], new_target[key], places=6, msg=key)

    def test_interrupt_mid_blend_continues_from_current_interpolated_value(self):
        # ブレンド途中でさらに別キーへ割り込むと、その時点の補間値から新しいブレンドが
        # 始まる (旧ターゲットや直前ターゲットへ一旦スナップすることがない=跳ばない)。
        clock = FakeClock(0.0)
        blender = c.EmotionPoseBlender(now_fn=clock)
        blend_sec = 1.0

        blender.tick(("joy", 1.0), blend_sec)  # 初回: joy に確定
        clock.now = 0.4
        blender.tick(("anger", 1.0), blend_sec)  # joy -> anger のブレンド開始 (t=0.4)
        clock.now = 0.7
        mid_blend_pose = blender.tick(("anger", 1.0), blend_sec)  # anger へ向け補間中

        interrupted = blender.tick(("fear", 1.0), blend_sec)  # 同時刻で fear に割り込み

        for key in c._BASE_POSE_KEYS:
            self.assertAlmostEqual(interrupted[key], mid_blend_pose[key], places=6, msg=key)

    def test_blend_sec_zero_is_immediate_target(self):
        # blend_sec<=0 は即座に target (旧挙動と等価)。
        clock = FakeClock(0.0)
        blender = c.EmotionPoseBlender(now_fn=clock)
        blender.tick(("joy", 1.0), 0.4)

        result = blender.tick(("anger", 1.0), 0.0)

        self.assertEqual(result, c.EMOTION_BASE_POSE["anger"])

    def test_active_none_is_treated_as_normal(self):
        # active=None (active_idle_emotion() が None を返すケース) は "normal" 扱い。
        clock = FakeClock(0.0)
        blender = c.EmotionPoseBlender(now_fn=clock)

        result = blender.tick(None, 0.4)

        self.assertEqual(result, c.EMOTION_BASE_POSE["normal"])


class NoSnapInvariantTests(unittest.TestCase):
    """base_pose 配線そのものが新たなスナップを生まないことの確認。"""

    def test_speech_pose_params_matches_idle_normal_params_at_t_zero_given_same_base_pose(self):
        # 同じ base_pose dict と同じ motion を渡したとき、speech_pose_params(t=0) の
        # 各キーが idle_normal_params(0.0) と一致する (=base_pose 配線そのものは
        # 新たなスナップを持ち込んでいない)。motion はゼロでない値で確認する。
        motion = make_motion(pupil_x=0.3, blink=-2.0, rotate_yaw=1.0)
        # eyebrow: 発話系 (speech_pose_params) では最終的に blink から
        # speech_eyebrow_from_blink() で再導出される (base_pose 導入前からの既存仕様。
        # tests/test_speech_pose_blend.py の
        # test_non_rotation_keys_match_live_at_t_zero_no_jump 参照)。ここでは
        # base_pose["eyebrow"] をその式に一致させて構成し、比較を成立させる。
        blink_base = -1.0
        base_pose = {
            "rotate_pitch": -1.2,
            "rotate_yaw": 0.4,
            "rotate_roll": -0.3,
            "eyebrow": c.speech_eyebrow_from_blink(blink_base + motion["blink"]),
            "blink": blink_base,
            "pupil_x": 2.0,
            "pupil_y": -1.5,
            "smile": 0.1,
        }

        speech = c.speech_pose_params(t=0.0, base_t=0.0, motion=motion, base_pose=base_pose)
        idle = c.idle_normal_params(0.0, motion=motion, base_pose=base_pose)

        for key in ("rotate_pitch", "rotate_yaw", "rotate_roll", "blink", "eyebrow", "pupil_x", "pupil_y"):
            self.assertAlmostEqual(speech[key], idle[key], places=4, msg=key)
        # smile: speech_pose_params は smile キー自体を返さない (base_pose 導入前からの
        # 既存仕様。blend 計算はするが、pose = apply_quat_to_params({}, ...) で pose を
        # {} から再構築する際に smile が引き継がれない)。base_pose 配線の対象外として
        # 比較しない。
        self.assertNotIn("smile", speech)


class BasePoseNoneLegacyBehaviorTests(unittest.TestCase):
    """base_pose=None (省略時) の従来挙動が変わらないことの確認。"""

    def test_idle_normal_params_pupil_x_unchanged_for_disgust_without_base_pose(self):
        params = c.idle_normal_params(0.0, idle_emotion_mode="idle_disgust")
        self.assertEqual(params["pupil_x"], 5.0)


if __name__ == "__main__":
    unittest.main()
