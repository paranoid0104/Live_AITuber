"""発話中の頭部モーション (音声 RMS エンベロープ駆動の頷き) のテスト。

背景: 当初は「準周期の正弦波和」(SPEECH_HEAD_MOTION) で yaw/roll を揺らしていたが、
喋りの内容と無関係に数秒周期で首を振り続けるため不自然だった (運用評価)。これを
speech_head_motion.py (声の強弱=RMS エンベロープに連動する頷き) に置き換えた。

このファイルは speech_head_motion モジュール単体のテスト (chatbot_api を経由しない)。
speech_pose_params の head_motion 引数の挙動 (duration フェードアウト等) は
tests/test_speech_blink.py / tests/test_speech_pose_blend.py 側で検証する。
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import speech_head_motion as shm


LEAD_SILENCE_N = int(round(0.3 / shm.HOP_SECONDS))
BURST_N = int(round(0.6 / shm.HOP_SECONDS))
# 句間の無音は、頷き (2段 LPF、時定数 NOD_LPF_TAU_SECONDS) が十分減衰しきる長さ (1.2s)
# を確保する。無音明けの句頭検出に必要な SILENCE_MIN_SECONDS (0.12s) より十分長い。
GAP_SILENCE_N = int(round(1.2 / shm.HOP_SECONDS))
# 第2句の句頭が発話終端から PHRASE_MIN_TAIL_SECONDS (1.0s) 以上手前になる長さにする
# (それより終端に近い句頭は向きを変えない仕様)。
TAIL_SILENCE_N = int(round(0.6 / shm.HOP_SECONDS))


def make_synthetic_envelope() -> np.ndarray:
    """無音→バースト→無音(長め)→バースト→無音、の合成エンベロープ (0..1、HOP_SECONDS 間隔)。"""
    return np.concatenate([
        np.zeros(LEAD_SILENCE_N),
        np.full(BURST_N, 0.9),
        np.zeros(GAP_SILENCE_N),
        np.full(BURST_N, 0.9),
        np.zeros(TAIL_SILENCE_N),
    ])


class BuildHeadMotionNodTests(unittest.TestCase):
    """項目1: バースト立ち上がり直後に pitch が正 (下向き) のピークを持ち、
    無音区間で 0 付近へ戻る。"""

    def test_pitch_peaks_after_burst_onset_and_decays_in_silence(self):
        env = make_synthetic_envelope()
        curve = shm.build_head_motion(env, seed="nod-test")
        pitch = curve["rotate_pitch"]

        first_burst_start = LEAD_SILENCE_N
        first_burst_end = first_burst_start + BURST_N
        gap_end = first_burst_end + GAP_SILENCE_N

        # バースト中に 0.8° を超えるピークが立つ (=頷きが起きる)。
        self.assertGreater(pitch[first_burst_start:first_burst_end].max(), 0.8)
        # 常に非負 (頷き=下向きのみで、逆方向には振らない)。
        self.assertTrue((pitch >= -1e-9).all())
        # 十分長い無音 (1.2s、頷きの2段LPFが減衰しきる長さ) の終わり際は 0 付近まで戻る。
        self.assertLess(pitch[gap_end - 1], 0.3)


class BuildHeadMotionPhraseOrientationTests(unittest.TestCase):
    """項目2: 句頭で yaw 目標が変わり、句中は (ほぼ) 保持される。"""

    def test_yaw_changes_at_phrase_onset_and_holds_during_phrase(self):
        env = make_synthetic_envelope()
        curve = shm.build_head_motion(env, seed="phrase-test")
        yaw = curve["rotate_yaw"]

        first_burst_start = LEAD_SILENCE_N
        first_burst_end = first_burst_start + BURST_N

        # 第1句の終盤 (目標に収束済み) と第2句の終盤で yaw の値が変わっている
        # (=句が変われば向きの目標も変わる)。
        end_of_first_phrase = yaw[first_burst_end - 5]
        end_of_second_phrase = yaw[-5]
        self.assertNotAlmostEqual(end_of_first_phrase, end_of_second_phrase, places=2)

        # 句の中盤区間では大きくは動かない (目標へ収束して「留まる」)。
        mid_segment = yaw[first_burst_start + 15 : first_burst_end - 5]
        self.assertLess(mid_segment.max() - mid_segment.min(), 0.5)


    def test_short_pauses_do_not_retarget_yaw_every_phrase(self):
        # 間 (ま) の多い発話 (0.3s 発声 + 0.3s 無音の繰り返し) でも、向きの切り替えは
        # PHRASE_MIN_INTERVAL_SECONDS に 1 回まで。無音明けのたびに左右反転すると
        # 首を振り続ける「イヤイヤ」になる (実音声 Fear_w07_1 で確認した退行の防止)。
        chunk = int(round(0.3 / shm.HOP_SECONDS))
        env = np.concatenate([np.full(chunk, 0.9), np.zeros(chunk)] * 6)  # 3.6s、句頭 6 回
        rng_targets = []

        class RecordingRandom(shm.random.Random):
            def uniform(self, a, b):
                value = super().uniform(a, b)
                if (a, b) == (shm.PHRASE_YAW_MIN_DEG, shm.PHRASE_YAW_MAX_DEG):
                    rng_targets.append(value)
                return value

        original = shm.random.Random
        shm.random.Random = RecordingRandom
        try:
            shm.build_head_motion(env, seed="pause-test")
        finally:
            shm.random.Random = original

        max_retargets = int(3.6 / shm.PHRASE_MIN_INTERVAL_SECONDS) + 1
        self.assertGreaterEqual(len(rng_targets), 1)
        self.assertLessEqual(len(rng_targets), max_retargets)


class BuildHeadMotionSeedTests(unittest.TestCase):
    """項目3: 同じ seed で同一曲線 / 違う seed で yaw が違う。"""

    def test_same_seed_reproduces_identical_curve(self):
        env = make_synthetic_envelope()
        curve_a = shm.build_head_motion(env, seed="same-seed")
        curve_b = shm.build_head_motion(env, seed="same-seed")

        np.testing.assert_array_equal(curve_a["rotate_yaw"], curve_b["rotate_yaw"])
        np.testing.assert_array_equal(curve_a["rotate_pitch"], curve_b["rotate_pitch"])
        np.testing.assert_array_equal(curve_a["rotate_roll"], curve_b["rotate_roll"])

    def test_different_seed_changes_yaw_trajectory(self):
        env = make_synthetic_envelope()
        curve_a = shm.build_head_motion(env, seed="seed-a")
        curve_b = shm.build_head_motion(env, seed="seed-b")

        self.assertFalse(np.allclose(curve_a["rotate_yaw"], curve_b["rotate_yaw"]))


class BuildHeadMotionSmoothnessAndClampTests(unittest.TestCase):
    """項目4: 曲線が滑らか (隣接サンプル差の上限) かつ face_idle_engine の
    FINAL_POSE_CLAMP 内。"""

    def test_curve_is_smooth_and_within_final_pose_clamp(self):
        import face_idle_engine as fie

        env = make_synthetic_envelope()
        curve = shm.build_head_motion(env, seed="smooth-test")

        pitch_lo, pitch_hi = fie.FINAL_POSE_CLAMP["rotate_pitch"]
        yaw_lo, yaw_hi = fie.FINAL_POSE_CLAMP["rotate_yaw"]
        roll_lo, roll_hi = fie.FINAL_POSE_CLAMP["rotate_roll"]

        for key, (lo, hi) in (
            ("rotate_pitch", (pitch_lo, pitch_hi)),
            ("rotate_yaw", (yaw_lo, yaw_hi)),
            ("rotate_roll", (roll_lo, roll_hi)),
        ):
            values = curve[key]
            self.assertTrue(((values >= lo) & (values <= hi)).all(), msg=f"{key} out of clamp")
            # 実測 (tts_distill/phase4_samples) では最大角速度は pitch<=15deg/s,
            # yaw/roll<=10deg/s に収まっている。1サンプル (HOP_SECONDS) あたりの
            # 差分がそれを大きく超えないこと (滑らかさの目安、余裕を持たせて 1.0deg/hop)。
            self.assertLess(np.abs(np.diff(values)).max(), 1.0, msg=f"{key} not smooth")


class BuildHeadMotionEmptyEnvelopeTests(unittest.TestCase):
    """項目5: 空エンベロープ -> None、sample_head_motion(None, t) -> 全 0。"""

    def test_empty_envelope_returns_none(self):
        self.assertIsNone(shm.build_head_motion(np.array([]), seed="empty"))

    def test_sample_head_motion_of_none_is_all_zero(self):
        result = shm.sample_head_motion(None, 1.23)
        self.assertEqual(result, {"rotate_pitch": 0.0, "rotate_yaw": 0.0, "rotate_roll": 0.0})


class SampleHeadMotionInterpolationTests(unittest.TestCase):
    def test_linear_interpolation_between_samples(self):
        curve = {
            "rotate_pitch": np.array([0.0, 2.0]),
            "rotate_yaw": np.array([0.0, 0.0]),
            "rotate_roll": np.array([0.0, 0.0]),
        }
        half_t = shm.HOP_SECONDS * 0.5
        result = shm.sample_head_motion(curve, half_t)
        self.assertAlmostEqual(result["rotate_pitch"], 1.0, places=6)

    def test_out_of_range_clamps_to_edge_values(self):
        curve = {
            "rotate_pitch": np.array([0.5, 1.5, 2.5]),
            "rotate_yaw": np.array([0.0, 0.0, 0.0]),
            "rotate_roll": np.array([0.0, 0.0, 0.0]),
        }
        before = shm.sample_head_motion(curve, -1.0)
        after = shm.sample_head_motion(curve, 999.0)
        self.assertEqual(before["rotate_pitch"], 0.5)
        self.assertEqual(after["rotate_pitch"], 2.5)


class AudioEnvelopeTests(unittest.TestCase):
    def test_missing_file_returns_empty_array(self):
        env = shm.audio_envelope("does_not_exist.wav")
        self.assertEqual(len(env), 0)


class SpeechPoseParamsDurationFadeOutTests(unittest.TestCase):
    """項目6: speech_pose_params に duration を渡すと t=duration でデルタ 0
    (=speech_ready_base_pose と一致)。head_motion 引数版に書き換え済み。"""

    def test_delta_is_zero_at_duration_with_explicit_head_motion(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import chatbot_api as c

        class IdleEmotionOverride:
            def __init__(self, mode: str):
                self.mode = mode
                self.previous = c.IDLE_EMOTION_OVERRIDE

            def __enter__(self):
                c.IDLE_EMOTION_OVERRIDE = self.mode

            def __exit__(self, exc_type, exc, tb):
                c.IDLE_EMOTION_OVERRIDE = self.previous

        duration = 3.0
        head_motion = {"rotate_pitch": 2.0, "rotate_yaw": -1.5, "rotate_roll": 0.5}
        with IdleEmotionOverride("idle_fear"):
            ready = c.speech_ready_base_pose(base_t=0.0)
            pose = c.speech_pose_params(t=duration, base_t=0.0, duration=duration, head_motion=head_motion)

        self.assertAlmostEqual(pose["rotate_pitch"], ready["rotate_pitch"], places=4)
        self.assertAlmostEqual(pose["rotate_yaw"], ready["rotate_yaw"], places=4)
        self.assertAlmostEqual(pose["rotate_roll"], ready["rotate_roll"], places=4)


class _PatchedBlinkCueProbs:
    """BLINK_CUE_*_PROB を一時的に上書きするコンテキストマネージャ。

    確率を 0.0/1.0 に固定して blink_cues を決定的にテストするためのもの
    (IdleEmotionOverride と同じ「一時上書き→復元」パターン、tests/test_speech_blink.py 参照)。
    """

    def __init__(self, onset=None, pause=None, end=None):
        self._overrides = {"onset": onset, "pause": pause, "end": end}
        self._orig = {}

    def __enter__(self):
        self._orig = {
            "onset": shm.BLINK_CUE_ONSET_PROB,
            "pause": shm.BLINK_CUE_PAUSE_PROB,
            "end": shm.BLINK_CUE_END_PROB,
        }
        if self._overrides["onset"] is not None:
            shm.BLINK_CUE_ONSET_PROB = self._overrides["onset"]
        if self._overrides["pause"] is not None:
            shm.BLINK_CUE_PAUSE_PROB = self._overrides["pause"]
        if self._overrides["end"] is not None:
            shm.BLINK_CUE_END_PROB = self._overrides["end"]
        return self

    def __exit__(self, exc_type, exc, tb):
        shm.BLINK_CUE_ONSET_PROB = self._orig["onset"]
        shm.BLINK_CUE_PAUSE_PROB = self._orig["pause"]
        shm.BLINK_CUE_END_PROB = self._orig["end"]


class BlinkCuesTests(unittest.TestCase):
    """発話中の瞬目リクエストのきっかけ時刻 (blink_cues) のテスト。"""

    def test_empty_envelope_returns_empty_list(self):
        self.assertEqual(shm.blink_cues(np.array([]), seed="empty"), [])

    def test_cues_include_onset_pause_and_end_when_probabilities_are_one(self):
        env = make_synthetic_envelope()
        with _PatchedBlinkCueProbs(onset=1.0, pause=1.0, end=1.0):
            cues = shm.blink_cues(env, seed="prob-one")

        duration = len(env) * shm.HOP_SECONDS
        expected_onset = shm.BLINK_CUE_ONSET_SECONDS
        expected_pause = (LEAD_SILENCE_N + BURST_N) * shm.HOP_SECONDS
        expected_end = duration - shm.BLINK_CUE_END_LEAD_SECONDS

        self.assertEqual(cues, sorted(cues))
        self.assertEqual(len(cues), 3)
        self.assertAlmostEqual(cues[0], expected_onset, places=6)
        self.assertAlmostEqual(cues[1], expected_pause, places=6)
        self.assertAlmostEqual(cues[2], expected_end, places=6)

    def test_probabilities_zero_yield_no_cues(self):
        env = make_synthetic_envelope()
        with _PatchedBlinkCueProbs(onset=0.0, pause=0.0, end=0.0):
            cues = shm.blink_cues(env, seed="prob-zero")
        self.assertEqual(cues, [])

    def test_leading_silence_run_is_not_a_pause_cue(self):
        n_lead = int(round(0.5 / shm.HOP_SECONDS))
        n_burst = int(round(0.6 / shm.HOP_SECONDS))
        env = np.concatenate([np.zeros(n_lead), np.full(n_burst, 0.9)])
        with _PatchedBlinkCueProbs(onset=0.0, pause=1.0, end=0.0):
            cues = shm.blink_cues(env, seed="lead-test")
        self.assertEqual(cues, [])

    def test_trailing_silence_run_is_not_a_pause_cue(self):
        # 発話終端まで続く無音 run は文末 cue が担当するので、句の切れ目 (pause) には
        # しない。ここでは end_prob=0.0 にして pause 判定だけを見る。
        n_burst = int(round(0.6 / shm.HOP_SECONDS))
        n_tail = int(round(0.5 / shm.HOP_SECONDS))
        env = np.concatenate([np.full(n_burst, 0.9), np.zeros(n_tail)])
        with _PatchedBlinkCueProbs(onset=0.0, pause=1.0, end=0.0):
            cues = shm.blink_cues(env, seed="tail-test")
        self.assertEqual(cues, [])

    def test_end_cue_dropped_when_too_close_to_pause_cue(self):
        hop = shm.HOP_SECONDS
        n_burst1 = int(round(0.3 / hop))
        n_gap = int(round(shm.SILENCE_MIN_SECONDS / hop)) + 1  # 閾値をわずかに超える無音
        n_burst2 = int(round(0.06 / hop))
        env = np.concatenate([np.full(n_burst1, 0.9), np.zeros(n_gap), np.full(n_burst2, 0.9)])
        with _PatchedBlinkCueProbs(onset=0.0, pause=1.0, end=1.0):
            cues = shm.blink_cues(env, seed="close-test")

        duration = len(env) * hop
        expected_pause = n_burst1 * hop
        end_t = duration - shm.BLINK_CUE_END_LEAD_SECONDS
        # このテストの前提: 生成したエンベロープでは実際に end/pause が近接する。
        self.assertLess(abs(end_t - expected_pause), shm.BLINK_CUE_MIN_GAP_SECONDS)
        self.assertEqual(len(cues), 1)
        self.assertAlmostEqual(cues[0], expected_pause, places=6)

    def test_same_seed_reproduces_identical_cues(self):
        env = make_synthetic_envelope()
        cues_a = shm.blink_cues(env, seed="same-cue-seed")
        cues_b = shm.blink_cues(env, seed="same-cue-seed")
        self.assertEqual(cues_a, cues_b)

    def test_blink_cues_does_not_affect_head_motion_curve(self):
        # blink_cues は head_motion (random.Random(seed)) と独立した乱数系列
        # (":blink" サフィックス) を使うので、呼び出し順序に関わらず build_head_motion の
        # 結果は変わらない (=この関数を追加しても既存の頭部モーションは不変)。
        env = make_synthetic_envelope()
        curve_before = shm.build_head_motion(env, seed="indep-test")
        shm.blink_cues(env, seed="indep-test")
        curve_after = shm.build_head_motion(env, seed="indep-test")
        for key in ("rotate_pitch", "rotate_yaw", "rotate_roll"):
            np.testing.assert_array_equal(curve_before[key], curve_after[key])


if __name__ == "__main__":
    unittest.main()
