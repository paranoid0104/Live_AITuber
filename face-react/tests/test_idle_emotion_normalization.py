"""独り言 (idle) の表情が配信中ずっと normal のまま変わらなかったバグの回帰テスト
(2026-08-22)。

原因は2つで、どちらも idle モーション経路 (active_idle_emotion -> base_pose_for_idle_emotion
-> EMOTION_BASE_POSE / EMOTION_MOTION_PROFILES) をずっと殺していた:

1. current_emotion_scores() が brain の /api/emotion "discrete" (9ラベル体系:
   curiosity/anger_serious/embarrassment を含む) をラベル変換なしで拾っていたため、
   独り言の93%を占める curiosity 等が Plutchik 8種のキーしか見ない辞書内包表記で
   常に 0.0 扱いになっていた。normalize_plutchik_emotion_scores() (今回追加した
   純関数、resolve_request_emotion 等が既に使っている normalize_plutchik_emotion /
   BRAIN_EMOTION_TO_PLUTCHIK と同じ変換表を使う) で変換してから拾うよう修正した。
2. EMOTION_IDLE_THRESHOLD が 0.6 のままだと、独り言の感情は brain 側の
   _cap_idle_emotion で 0.4 前後まで減衰されるため構造的に届かなかった。0.35 に
   下げて、減衰後の典型値 (実測 joy 0.407 / curiosity 0.377 程度) を拾えるようにした。

tests/test_viseme_emotion_routing.py (normalize_plutchik_emotion の基礎テスト) と
tests/test_speech_emotion_override.py (current_emotion_scores を差し替える流儀:
HTTP 依存の関数をダミーに置き換えて brain 起動有無に依存しないようにする) と
同じ流儀を踏襲する。
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chatbot_api as c


class NormalizePlutchikEmotionScoresTests(unittest.TestCase):
    """current_emotion_scores() から切り出した純関数 normalize_plutchik_emotion_scores()
    の単体テスト。HTTP 非依存なので brain 起動不要で決定論的に検証できる。
    """

    def test_curiosity_converts_to_anticipation_and_is_the_max_key(self):
        # 独り言でよくある curiosity 優勢のケース (タスクの実測分布を模した例)。
        raw = {"curiosity": 0.5, "joy": 0.2}
        result = c.normalize_plutchik_emotion_scores(raw)
        self.assertEqual(result, {"anticipation": 0.5, "joy": 0.2})
        self.assertEqual(max(result.items(), key=lambda kv: kv[1])[0], "anticipation")

    def test_anger_serious_converts_to_anger(self):
        result = c.normalize_plutchik_emotion_scores({"anger_serious": 0.7})
        self.assertEqual(result, {"anger": 0.7})

    def test_embarrassment_and_neutral_are_dropped(self):
        # Plutchik 8種に対応先が無いラベルは黙って捨てる (0.0 化ではなくキー自体が無い)。
        result = c.normalize_plutchik_emotion_scores({"embarrassment": 0.8, "neutral": 0.9})
        self.assertEqual(result, {})

    def test_native_plutchik_labels_pass_through_unchanged(self):
        # brain の discrete は joy/sadness/surprise/fear を Plutchik と同じ綴りで
        # 返す (DISCRETE_EMOTIONS と PLUTCHIK_EMOTIONS の共通部分)。
        raw = {"joy": 0.6, "sadness": 0.1, "surprise": 0.3, "fear": 0.2}
        self.assertEqual(c.normalize_plutchik_emotion_scores(raw), raw)

    def test_colliding_labels_take_max_not_sum(self):
        # anger (0.3) と anger_serious (0.6、変換後も anger) が同時に非ゼロな場合、
        # 同じ「怒り」信号の二重計上を避けるため合算ではなく max を取る
        # (brain の discrete_emotions はこの2つを独立に同時保持しうる)。
        result = c.normalize_plutchik_emotion_scores({"anger": 0.3, "anger_serious": 0.6})
        self.assertEqual(result, {"anger": 0.6})

    def test_colliding_labels_take_max_regardless_of_dict_order(self):
        result = c.normalize_plutchik_emotion_scores({"anger_serious": 0.2, "anger": 0.9})
        self.assertEqual(result, {"anger": 0.9})

    def test_scores_are_clamped_to_unit_range(self):
        result = c.normalize_plutchik_emotion_scores({"joy": 5.0, "sadness": -3.0})
        self.assertEqual(result, {"joy": 1.0, "sadness": 0.0})

    def test_non_numeric_value_is_skipped_without_exception(self):
        result = c.normalize_plutchik_emotion_scores({"joy": "not-a-number", "fear": 0.4})
        self.assertEqual(result, {"fear": 0.4})

    def test_non_dict_input_returns_empty_dict(self):
        self.assertEqual(c.normalize_plutchik_emotion_scores(None), {})
        self.assertEqual(c.normalize_plutchik_emotion_scores([]), {})

    def test_empty_dict_input_returns_empty_dict(self):
        self.assertEqual(c.normalize_plutchik_emotion_scores({}), {})


class ActiveIdleEmotionCuriosityRegressionTests(unittest.TestCase):
    """独り言でよくある curiosity (brain 側の減衰後は 0.35-0.45 程度) が、
    ラベル正規化 + 閾値引き下げの両方を経て実際に idle 表情へ反映されることの
    回帰テスト。

    current_emotion_scores() 自体は HTTP に依存するため、
    tests/test_speech_emotion_override.py の ActiveIdleEmotionOverrideTests と
    同じ流儀で c.current_emotion_scores を決定論的なダミーに差し替える。
    """

    def setUp(self):
        self._orig_current_emotion_scores = c.current_emotion_scores
        self._orig_live_server_instance = c._LIVE_SERVER_INSTANCE
        c._LIVE_SERVER_INSTANCE = None

    def tearDown(self):
        c.current_emotion_scores = self._orig_current_emotion_scores
        c._LIVE_SERVER_INSTANCE = self._orig_live_server_instance

    def _stub_polled_scores(self, raw_discrete: dict) -> None:
        # current_emotion_scores() 本体が実際にキャッシュへ入れる直前に行う変換
        # (normalize_plutchik_emotion_scores -> EMOTION_IDLE_PROFILES 全キーで0埋め)
        # を再現する。変換自体の正しさは NormalizePlutchikEmotionScoresTests が
        # 担保しているので、ここでは本物の関数をそのまま使う。
        normalized = c.normalize_plutchik_emotion_scores(raw_discrete)
        c.current_emotion_scores = lambda: {
            emotion: normalized.get(emotion, 0.0) for emotion in c.EMOTION_IDLE_PROFILES
        }

    def test_curiosity_point_four_is_picked_up_as_anticipation(self):
        # 0.4 は brain の _cap_idle_emotion 後によく出る典型値。
        self._stub_polled_scores({"curiosity": 0.4})
        self.assertEqual(c.active_idle_emotion(), ("anticipation", 0.4))

    def test_realistic_decayed_curiosity_score_crosses_new_threshold(self):
        # タスクの実測値 (0.377) を再現。旧閾値 0.6 では構造的に絶対届かなかった帯域。
        self._stub_polled_scores({"curiosity": 0.377})
        result = c.active_idle_emotion()
        self.assertIsNotNone(result)
        self.assertEqual(result[0], "anticipation")
        self.assertAlmostEqual(result[1], 0.377, places=3)

    def test_score_just_below_threshold_still_returns_none(self):
        self._stub_polled_scores({"curiosity": 0.34})
        self.assertIsNone(c.active_idle_emotion())

    def test_score_exactly_at_threshold_is_active(self):
        self._stub_polled_scores({"curiosity": c.EMOTION_IDLE_THRESHOLD})
        result = c.active_idle_emotion()
        self.assertEqual(result, ("anticipation", c.EMOTION_IDLE_THRESHOLD))

    def test_base_pose_for_idle_emotion_uses_anticipation_entry_when_curiosity_active(self):
        # 修正前は curiosity がどんなスコアでも base_pose_for_idle_emotion() は
        # 常に EMOTION_BASE_POSE["normal"] を返していた (今回のバグそのもの)。
        # 2026-08-25 から anticipation のポーズ内容は意図的に normal と同一 (運用判断)
        # のため、値比較では normal と区別できない。関数は EMOTION_BASE_POSE の dict を
        # コピーせず返す実装なので、同一性 (assertIs) で anticipation 側が選ばれている
        # ことを確認する。
        self._stub_polled_scores({"curiosity": 0.4})
        pose = c.base_pose_for_idle_emotion()
        self.assertIs(pose, c.EMOTION_BASE_POSE["anticipation"])

    def test_anger_serious_alone_is_picked_up_as_anger_pose(self):
        # curiosity 以外 (anger_serious) でも同じ経路で正しく変換されることの確認。
        self._stub_polled_scores({"anger_serious": 0.5})
        pose = c.base_pose_for_idle_emotion()
        self.assertEqual(pose, c.EMOTION_BASE_POSE["anger"])

    def test_embarrassment_alone_falls_back_to_normal(self):
        # Plutchik に対応先が無いラベルのみの場合は、修正後も (正しく) normal のまま。
        self._stub_polled_scores({"embarrassment": 0.9})
        self.assertIsNone(c.active_idle_emotion())
        self.assertEqual(c.base_pose_for_idle_emotion(), c.EMOTION_BASE_POSE["normal"])


class EmotionIdleThresholdRegressionTests(unittest.TestCase):
    """定数変更 (0.6 -> 0.35) の直接的な確認 (test_speech_pose_blend.py の
    SpeechReadyPrepareSecondsRegressionTests と同じ流儀)。"""

    def test_threshold_constant_is_lowered_to_point_three_five(self):
        self.assertEqual(c.EMOTION_IDLE_THRESHOLD, 0.35)


if __name__ == "__main__":
    unittest.main()
