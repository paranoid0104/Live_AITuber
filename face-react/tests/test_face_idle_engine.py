import math
import random
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import face_idle_engine as fie


def run_sim(emotion, seed, minutes=10.0, dt=1.0 / 20.0):
    rng = random.Random(seed)
    engine = fie.FaceIdleEngine(rng=rng)
    engine.set_emotion(emotion)
    steps = int(minutes * 60.0 / dt)
    outputs = []
    for _ in range(steps):
        outputs.append(engine.tick(dt))
    return engine, outputs


class FaceIdleEngineTenMinuteSimTests(unittest.TestCase):
    """normal 感情で 10 分 (dt=1/20) シミュレーションし、統計的な妥当性を検証する。"""

    @classmethod
    def setUpClass(cls):
        cls.engine, cls.outputs = run_sim("normal", seed=1234)
        cls.minutes = 10.0

    def test_blink_rate_within_expected_band(self):
        rate_per_min = self.engine._blink_count / self.minutes
        self.assertGreaterEqual(rate_per_min, 12.0)
        self.assertLessEqual(rate_per_min, 24.0)

    def test_no_refractory_violations_for_primary_blinks(self):
        primary_onsets = [t for t, is_second in self.engine.blink_log if not is_second]
        for prev_t, next_t in zip(primary_onsets, primary_onsets[1:]):
            gap = next_t - prev_t
            self.assertGreaterEqual(gap, fie.BLINK_REFRACTORY_S - 1e-9)

    def test_double_blink_rate_within_expected_band(self):
        ratio = self.engine._double_blink_count / self.engine._blink_count
        self.assertGreaterEqual(ratio, 0.08)
        self.assertLessEqual(ratio, 0.16)

    def test_posture_change_events_occur_at_expected_cadence(self):
        # 平均間隔 35s の場合、10 分間で理論上 ~17 回発生する。
        # 統計的なばらつきを見込んで余裕を持たせた範囲で検証する。
        self.assertGreaterEqual(self.engine._posture_event_count, 5)
        self.assertLessEqual(self.engine._posture_event_count, 35)

    def test_all_outputs_within_final_clamp(self):
        clamp_keys = {
            "rotate_pitch": "rotate_pitch",
            "rotate_yaw": "rotate_yaw",
            "rotate_roll": "rotate_roll",
            "pupil_x": "pupil_x",
            "pupil_y": "pupil_y",
            "blink": "blink",
        }
        for out in self.outputs:
            clamped = fie.clamp_final_pose(out)
            for key in clamp_keys:
                self.assertAlmostEqual(out[key], clamped[key], places=6, msg=f"{key} out of clamp range: {out[key]}")


class FaceIdleEngineEmotionComparisonTests(unittest.TestCase):
    """sadness/fear の瞬目頻度が normal と統計的に異なることを検証する。"""

    def test_sadness_blink_interval_longer_than_normal(self):
        normal_rates = []
        sadness_rates = []
        for seed in range(6):
            normal_engine, _ = run_sim("normal", seed, minutes=5.0)
            sadness_engine, _ = run_sim("sadness", seed, minutes=5.0)
            normal_rates.append(normal_engine._blink_count / 5.0)
            sadness_rates.append(sadness_engine._blink_count / 5.0)
        avg_normal = sum(normal_rates) / len(normal_rates)
        avg_sadness = sum(sadness_rates) / len(sadness_rates)
        self.assertLess(avg_sadness, avg_normal)

    def test_fear_blink_interval_shorter_than_normal(self):
        normal_rates = []
        fear_rates = []
        for seed in range(6):
            normal_engine, _ = run_sim("normal", seed, minutes=5.0)
            fear_engine, _ = run_sim("fear", seed, minutes=5.0)
            normal_rates.append(normal_engine._blink_count / 5.0)
            fear_rates.append(fear_engine._blink_count / 5.0)
        avg_normal = sum(normal_rates) / len(normal_rates)
        avg_fear = sum(fear_rates) / len(fear_rates)
        self.assertGreater(avg_fear, avg_normal)


class FaceIdleEngineEmotionTransitionTests(unittest.TestCase):
    def test_set_emotion_does_not_cause_instantaneous_output_jump(self):
        rng = random.Random(7)
        engine = fie.FaceIdleEngine(rng=rng)
        engine.set_emotion("normal")
        # ウォームアップしてから、切り替え直前・直後の出力を比較する。
        for _ in range(200):
            before = engine.tick(1 / 20)
        engine.set_emotion("fear")
        after = engine.tick(1 / 20)

        # rotate_*/pupil_* は L1-L3 の平滑化されたプロファイル値・保持済み姿勢状態に
        # 由来するため、感情切替の前後で連続的であるべき。eyebrow_delta/smile_delta
        # (L5) は感情に依存しない定常 OU ノイズなので、たまたま同じ tick で振れても
        # 「切替によるジャンプ」ではない (このテストの対象外)。
        for key in ("rotate_pitch", "rotate_yaw", "rotate_roll", "pupil_x", "pupil_y"):
            self.assertLess(
                abs(after[key] - before[key]),
                0.5,
                msg=f"{key} jumped from {before[key]} to {after[key]} on emotion switch",
            )


class FaceIdleEngineDtClampTests(unittest.TestCase):
    def test_large_dt_is_clamped_and_does_not_diverge(self):
        rng = random.Random(42)
        engine = fie.FaceIdleEngine(rng=rng)
        engine.set_emotion("normal")
        out = engine.tick(10.0)
        for key, value in out.items():
            self.assertTrue(math.isfinite(value), msg=f"{key}={value} is not finite")
        clamped = fie.clamp_final_pose(out)
        for key in ("rotate_pitch", "rotate_yaw", "rotate_roll", "pupil_x", "pupil_y", "blink"):
            self.assertAlmostEqual(out[key], clamped[key], places=6)

    def test_repeated_large_dt_ticks_stay_bounded(self):
        rng = random.Random(43)
        engine = fie.FaceIdleEngine(rng=rng)
        engine.set_emotion("sadness")
        for _ in range(50):
            out = engine.tick(10.0)
        for key, value in out.items():
            self.assertTrue(math.isfinite(value))
            self.assertLess(abs(value), 1000.0)


class FaceIdleEnginePerformanceTests(unittest.TestCase):
    def test_tick_is_fast_enough_for_20fps_rendering(self):
        rng = random.Random(99)
        engine = fie.FaceIdleEngine(rng=rng)
        engine.set_emotion("joy")
        iterations = 10000
        started = time.perf_counter()
        for _ in range(iterations):
            engine.tick(1 / 20)
        elapsed = time.perf_counter() - started
        per_tick_ms = (elapsed / iterations) * 1000.0
        self.assertLess(per_tick_ms, 1.0, msg=f"tick() averaged {per_tick_ms:.4f}ms, exceeds 1ms budget")


class FaceIdleEngineBasicShapeTests(unittest.TestCase):
    def test_tick_output_has_expected_keys(self):
        engine = fie.FaceIdleEngine(rng=random.Random(0))
        out = engine.tick(1 / 20)
        expected_keys = {
            "rotate_pitch",
            "rotate_yaw",
            "rotate_roll",
            "pupil_x",
            "pupil_y",
            "blink",
            "eyebrow_delta",
            "smile_delta",
        }
        self.assertEqual(set(out.keys()), expected_keys)

    def test_set_emotion_with_unknown_label_falls_back_to_normal(self):
        engine = fie.FaceIdleEngine(rng=random.Random(0))
        engine.set_emotion("not_a_real_emotion")
        self.assertEqual(engine._emotion, "normal")

    def test_set_emotion_with_none_falls_back_to_normal(self):
        engine = fie.FaceIdleEngine(rng=random.Random(0))
        engine.set_emotion(None)
        self.assertEqual(engine._emotion, "normal")


def run_speaking_sim(emotion, seed, speech_blink_rate_mult, speaking=True, minutes=10.0, dt=1.0 / 20.0):
    rng = random.Random(seed)
    engine = fie.FaceIdleEngine(rng=rng)
    engine.set_emotion(emotion)
    engine.speaking = speaking
    engine.speech_blink_rate_mult = speech_blink_rate_mult
    steps = int(minutes * 60.0 / dt)
    for _ in range(steps):
        engine.tick(dt)
    return engine


class FaceIdleEngineSpeechBlinkRateTests(unittest.TestCase):
    """発話中フラグ (speaking) + speech_blink_rate_mult による瞬目頻度の変化を検証する。"""

    def test_speaking_with_higher_mult_increases_blink_rate(self):
        minutes = 3.0
        baseline_rates = []
        boosted_rates = []
        for seed in range(6):
            baseline = run_speaking_sim("normal", seed, speech_blink_rate_mult=1.0, minutes=minutes)
            boosted = run_speaking_sim("normal", seed, speech_blink_rate_mult=2.0, minutes=minutes)
            baseline_rates.append(baseline._blink_count / minutes)
            boosted_rates.append(boosted._blink_count / minutes)
        avg_baseline = sum(baseline_rates) / len(baseline_rates)
        avg_boosted = sum(boosted_rates) / len(boosted_rates)
        self.assertGreater(avg_boosted, avg_baseline)

    def test_speaking_false_ignores_mult_and_matches_baseline_exactly(self):
        # speaking=False の間は speech_blink_rate_mult を変えても既存 (idle) の挙動と
        # 数値的に完全に同一でなければならない (発話していないのに倍率が漏れ出さないこと)。
        def run(mult):
            engine = run_speaking_sim("normal", seed=777, speech_blink_rate_mult=mult, speaking=False, minutes=2.0)
            return engine.blink_log

        self.assertEqual(run(1.0), run(3.0))


class RequestBlinkTests(unittest.TestCase):
    """request_blink() (発話の句切れ cue から呼ばれる瞬目リクエスト) の状態機械を検証する。"""

    def test_request_blink_succeeds_when_idle_and_not_refractory(self):
        engine = fie.FaceIdleEngine(rng=random.Random(1))
        engine.set_emotion("normal")
        before = len(engine.blink_log)
        result = engine.request_blink()
        self.assertTrue(result)
        self.assertEqual(len(engine.blink_log), before + 1)
        self.assertEqual(engine.requested_blink_count, 1)

    def test_request_blink_fails_while_blinking(self):
        engine = fie.FaceIdleEngine(rng=random.Random(2))
        engine.set_emotion("normal")
        self.assertTrue(engine.request_blink())
        self.assertNotEqual(engine._blink_state, "idle")
        self.assertFalse(engine.request_blink())

    def test_request_blink_fails_during_refractory(self):
        engine = fie.FaceIdleEngine(rng=random.Random(3))
        engine.set_emotion("normal")
        self.assertTrue(engine.request_blink())
        dt = 1.0 / 60.0
        for _ in range(200):
            engine.tick(dt)
            if engine._blink_state == "idle":
                break
        self.assertEqual(engine._blink_state, "idle")
        self.assertGreater(engine._blink_refractory, 0.0)
        self.assertFalse(engine.request_blink())


class FaceIdleEngineSpeechBlinkMaxGapTests(unittest.TestCase):
    """発話中の上限ギャップ (speech_blink_max_gap_s、瞬目間隔の裾を切るルール) を検証する。"""

    def test_primary_blink_gap_never_exceeds_jittered_cap_while_speaking(self):
        engine = fie.FaceIdleEngine(rng=random.Random(2024))
        engine.set_emotion("normal")
        engine.speaking = True
        engine.speech_blink_rate_mult = 0.5
        engine.speech_blink_max_gap_s = 4.0
        dt = 1.0 / 20.0
        for _ in range(int(20 * 60 / dt)):  # 20分
            engine.tick(dt)

        primary_times = [t for t, is_second in engine.blink_log if not is_second]
        max_gap = max(b - a for a, b in zip(primary_times, primary_times[1:]))
        # 上限 (±25%ゆらぎ) + 不応期 (0.4s、normal は timescale=1.0) + tick 粒度の余裕。
        allowed = 4.0 * (1.0 + fie.SPEECH_BLINK_MAX_GAP_JITTER) + 0.5
        self.assertLessEqual(max_gap, allowed, msg=f"max primary blink gap {max_gap} exceeded {allowed}")
        self.assertGreater(engine.gap_blink_count, 0)

    def test_max_gap_zero_matches_prior_speaking_only_behavior(self):
        # max_gap<=0 (デフォルト、または明示的に0) は無効。上限ギャップ導入前の
        # speaking のみのシミュレーション (run_speaking_sim) と完全に一致するはず。
        baseline = run_speaking_sim("normal", seed=901, speech_blink_rate_mult=1.0, minutes=2.0)

        engine = fie.FaceIdleEngine(rng=random.Random(901))
        engine.set_emotion("normal")
        engine.speaking = True
        engine.speech_blink_rate_mult = 1.0
        engine.speech_blink_max_gap_s = 0.0  # 明示的に無効化
        dt = 1.0 / 20.0
        for _ in range(int(2.0 * 60 / dt)):
            engine.tick(dt)

        self.assertEqual(engine.blink_log, baseline.blink_log)

    def test_speaking_false_ignores_max_gap_and_matches_baseline_exactly(self):
        # speaking=False の間は max_gap を設定しても self.rng の消費順・blink_log が
        # 数値的に完全に同一でなければならない (発話していないのに上限ルールが
        # 漏れ出さないこと)。
        def run(max_gap):
            rng = random.Random(321)
            engine = fie.FaceIdleEngine(rng=rng)
            engine.set_emotion("normal")
            engine.speaking = False
            engine.speech_blink_max_gap_s = max_gap
            for _ in range(6000):
                engine.tick(1 / 20)
            return engine.blink_log

        self.assertEqual(run(0.0), run(4.0))


if __name__ == "__main__":
    unittest.main()
