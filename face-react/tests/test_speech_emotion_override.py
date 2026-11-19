"""独り言 (独り言ストリーム) の文単位感情オーバーライドのテスト。

ChatbotPortraitServer は LivePortraitInferencer 等の重いモデルをロードするため
テストではインスタンス化しない。代わりに speech_emotion_override /
speech_emotion_override_at 属性だけを持つ duck-typed ダミーを使い、
chatbot_api モジュールの関数を直接テストする。
"""

import sys
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chatbot_api as c


class _FakeServer:
    """speech_emotion_override 系の属性だけを持つ ChatbotPortraitServer の代役。"""

    def __init__(self):
        self.speech_emotion_override: dict | None = None
        self.speech_emotion_override_at: float = 0.0


class ParseSentenceEmotionEventTests(unittest.TestCase):
    def test_valid_payload_parsed(self):
        self.assertEqual(
            c.parse_sentence_emotion_event({"primary": "sadness", "intensity": 0.8}),
            ("sadness", 0.8),
        )

    def test_missing_intensity_defaults_to_half(self):
        self.assertEqual(
            c.parse_sentence_emotion_event({"primary": "joy"}),
            ("joy", 0.5),
        )

    def test_absent_emotion_key_returns_none(self):
        # event.get("emotion") が None のケース (brain 側が emotion を送らない=旧経路)。
        self.assertIsNone(c.parse_sentence_emotion_event(None))

    def test_non_dict_payload_returns_none(self):
        self.assertIsNone(c.parse_sentence_emotion_event("joy"))
        self.assertIsNone(c.parse_sentence_emotion_event(123))

    def test_non_string_primary_returns_none(self):
        self.assertIsNone(c.parse_sentence_emotion_event({"primary": None}))
        self.assertIsNone(c.parse_sentence_emotion_event({"primary": 42}))
        self.assertIsNone(c.parse_sentence_emotion_event({}))

    def test_non_numeric_intensity_falls_back_to_default(self):
        self.assertEqual(
            c.parse_sentence_emotion_event({"primary": "fear", "intensity": "not-a-number"}),
            ("fear", 0.5),
        )

    def test_intensity_clamped_to_unit_range(self):
        self.assertEqual(
            c.parse_sentence_emotion_event({"primary": "anger", "intensity": 5.0}),
            ("anger", 1.0),
        )
        self.assertEqual(
            c.parse_sentence_emotion_event({"primary": "anger", "intensity": -3.0}),
            ("anger", 0.0),
        )

    def test_unknown_label_is_preserved_unnormalized(self):
        # 正規化 (Plutchik への丸め) はここでは行わない。呼び出し側
        # (resolve_request_emotion / resolve_speech_emotion_override) の責務。
        self.assertEqual(
            c.parse_sentence_emotion_event({"primary": "confused_label_xyz"}),
            ("confused_label_xyz", 0.5),
        )


class ChatCompleteSpeakRequestEmotionWiringTests(unittest.TestCase):
    """独り言ストリーム の sentence 分岐が組み立てる ChatCompleteSpeakRequest の再現テスト。"""

    def test_sentence_event_with_emotion_sets_request_emotion(self):
        parsed = c.parse_sentence_emotion_event({"primary": "sadness", "intensity": 0.4})
        request = c.ChatCompleteSpeakRequest(
            text="今日は少し疲れました",
            emotion=parsed[0] if parsed is not None else "default",
        )
        self.assertEqual(request.emotion, "sadness")

    def test_absent_emotion_key_keeps_legacy_default(self):
        parsed = c.parse_sentence_emotion_event(None)
        request = c.ChatCompleteSpeakRequest(
            text="いつも通りの一言",
            emotion=parsed[0] if parsed is not None else "default",
        )
        self.assertIsNone(parsed)
        self.assertEqual(request.emotion, "default")


class SpeechEmotionOverrideStateTests(unittest.TestCase):
    def test_set_then_resolve_returns_override(self):
        server = _FakeServer()
        c.set_speech_emotion_override(server, "sadness", 0.4)
        self.assertEqual(c.resolve_speech_emotion_override(server), ("sadness", 0.4))

    def test_clear_removes_override(self):
        server = _FakeServer()
        c.set_speech_emotion_override(server, "joy", 0.9)
        c.clear_speech_emotion_override(server)
        self.assertIsNone(server.speech_emotion_override)
        self.assertEqual(server.speech_emotion_override_at, 0.0)
        self.assertIsNone(c.resolve_speech_emotion_override(server))

    def test_ttl_expiry_returns_none(self):
        server = _FakeServer()
        c.set_speech_emotion_override(server, "fear", 0.7)
        just_inside_ttl = server.speech_emotion_override_at + c.SPEECH_EMOTION_OVERRIDE_TTL_SECONDS - 1
        just_outside_ttl = server.speech_emotion_override_at + c.SPEECH_EMOTION_OVERRIDE_TTL_SECONDS + 1
        self.assertEqual(c.resolve_speech_emotion_override(server, now=just_inside_ttl), ("fear", 0.7))
        self.assertIsNone(c.resolve_speech_emotion_override(server, now=just_outside_ttl))

    def test_unknown_label_normalizes_to_none_without_exception(self):
        server = _FakeServer()
        c.set_speech_emotion_override(server, "confused_label_xyz", 0.9)
        # normalize_plutchik_emotion が None を返す未知ラベルは例外を出さず None に落ちる。
        self.assertIsNone(c.resolve_speech_emotion_override(server))

    def test_none_server_returns_none(self):
        self.assertIsNone(c.resolve_speech_emotion_override(None))

    def test_no_override_set_returns_none(self):
        server = _FakeServer()
        self.assertIsNone(c.resolve_speech_emotion_override(server))


class ActiveIdleEmotionOverrideTests(unittest.TestCase):
    """active_idle_emotion() がオーバーライドをポーリング結果より優先することの確認。"""

    def setUp(self):
        # current_emotion_scores() は brain の /api/emotion に実際に HTTP アクセスする。
        # テスト環境で偶然 brain が起動していても結果が変わらないよう、決定論的な
        # ダミーに差し替える。
        self._orig_current_emotion_scores = c.current_emotion_scores
        self._orig_live_server_instance = c._LIVE_SERVER_INSTANCE
        c._LIVE_SERVER_INSTANCE = None

    def tearDown(self):
        c.current_emotion_scores = self._orig_current_emotion_scores
        c._LIVE_SERVER_INSTANCE = self._orig_live_server_instance

    def test_override_set_bypasses_polled_threshold(self):
        # 0.3 は EMOTION_IDLE_THRESHOLD 未満だが、明示的なオーバーライドなので
        # 閾値に関わらず必ず適用される。
        server = _FakeServer()
        c.set_speech_emotion_override(server, "sadness", 0.3)
        c.current_emotion_scores = lambda: {}
        self.assertEqual(c.active_idle_emotion(server=server), ("sadness", 0.3))

    def test_ttl_expired_override_falls_back_to_polled_scores(self):
        server = _FakeServer()
        server.speech_emotion_override = {"primary": "sadness", "intensity": 0.9}
        server.speech_emotion_override_at = 0.0  # 遠い過去 = 期限切れ
        c.current_emotion_scores = lambda: {"joy": 0.9}
        self.assertEqual(c.active_idle_emotion(server=server), ("joy", 0.9))

    def test_ttl_expired_override_with_no_polled_scores_returns_none(self):
        server = _FakeServer()
        server.speech_emotion_override = {"primary": "sadness", "intensity": 0.9}
        server.speech_emotion_override_at = 0.0
        c.current_emotion_scores = lambda: {}
        self.assertIsNone(c.active_idle_emotion(server=server))

    def test_clear_on_stream_end_falls_back_to_polled_behavior(self):
        # ストリーム終了時の finally: clear_speech_emotion_override(server) を模擬。
        server = _FakeServer()
        c.set_speech_emotion_override(server, "anger", 0.8)
        c.clear_speech_emotion_override(server)
        c.current_emotion_scores = lambda: {"trust": 0.7}
        self.assertEqual(c.active_idle_emotion(server=server), ("trust", 0.7))

    def test_no_server_argument_does_not_crash_and_uses_polled_scores(self):
        # server 未指定時は _LIVE_SERVER_INSTANCE (setUp で None にしてある) にフォールバック。
        c.current_emotion_scores = lambda: {"joy": 0.9}
        self.assertEqual(c.active_idle_emotion(), ("joy", 0.9))

    def test_explicit_idle_debug_mode_still_wins_over_override(self):
        # 手動デバッグ用の idle_<emotion> モード指定は、発話オーバーライドより優先される
        # (既存の明示的な開発者操作を壊さないための設計)。
        server = _FakeServer()
        c.set_speech_emotion_override(server, "sadness", 0.9)
        self.assertEqual(c.active_idle_emotion(mode="idle_joy", server=server), ("joy", 1.0))


class EmotionTtsParamsDisplayEmotionPriorityTests(unittest.TestCase):
    """emotion_tts_params() の display_emotion 優先ロジックのテスト。

    実環境の emotion_tts_style.json に依存しないよう、DEFAULT_EMOTION_TTS_STYLE_CONFIG
    相当の設定 (enabled=true) を load_emotion_tts_style_config() に差し替える。
    """

    _STYLE_CONFIG = {
        "enabled": True,
        "model_name": "yui_voice",
        "style_map": {
            "joy": "Happy",
            "anger": "Angry",
            "sadness": "Sad",
            "surprise": "Surprise",
            "fear": "Fear",
            "disgust": "Angry",
            "anticipation": "Happy",
            "trust": None,
        },
        "mode_override": {
            "Rage": {"style": "Angry", "weight_scale": 1.3},
            "Shutdown": {"style": "Sad", "weight_scale": 0.9},
            "Freeze": {"style": "Fear", "weight_scale": 1.0},
        },
        "weight": {"base": 0.6, "per_intensity": 0.9, "max": 2.0},
    }

    def setUp(self):
        patcher = unittest.mock.patch.object(
            c, "load_emotion_tts_style_config", return_value=self._STYLE_CONFIG
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_prefers_display_emotion_over_emotion(self):
        # 慰め文 (display_emotion=sadness) なのに入力コメント由来の emotion が
        # curiosity (=anticipation) のままでも、TTS スタイルは display_emotion を使う。
        payload = {
            "emotion": {"primary": "curiosity", "intensity": 0.9},
            "display_emotion": {"primary": "sadness", "intensity": 0.6},
        }
        params = c.emotion_tts_params(payload)
        self.assertEqual(params["style"], "Sad")
        self.assertEqual(params["style_weight"], 1.14)

    def test_falls_back_to_emotion_when_display_emotion_key_absent(self):
        payload = {"emotion": {"primary": "joy", "intensity": 0.7}}
        params = c.emotion_tts_params(payload)
        self.assertEqual(params["style"], "Happy")

    def test_falls_back_to_emotion_when_display_emotion_is_none(self):
        # brain 未対応 (display_emotion キーはあるが None) でも従来動作を維持する
        # (後方互換の核となるケース)。
        payload = {"emotion": {"primary": "anger", "intensity": 0.5}, "display_emotion": None}
        params = c.emotion_tts_params(payload)
        self.assertEqual(params["style"], "Angry")

    def test_mode_override_wins_over_display_emotion_style(self):
        # 内部モード (Rage/Shutdown/Freeze) の危機表現は display_emotion 由来の
        # スタイルより常に優先される。
        payload = {
            "display_emotion": {"primary": "joy", "intensity": 0.8},
            "mode": "Rage",
        }
        params = c.emotion_tts_params(payload)
        self.assertEqual(params["style"], "Angry")
        self.assertEqual(params["style_weight"], 1.72)


class ResolveRequestEmotionDisplayEmotionPriorityTests(unittest.TestCase):
    """resolve_request_emotion() の display_emotion 優先フォールバックのテスト。

    Plutchik 正規化そのものの基礎テストは test_viseme_emotion_routing.py 側にある。
    ここでは display_emotion 追加による優先順位のみを対象にする。
    """

    def test_prefers_display_emotion_dict_over_emotion_dict(self):
        last_brain_emotion = {
            "emotion": {"primary": "anger", "intensity": 0.9},
            "display_emotion": {"primary": "sadness", "intensity": 0.5},
        }
        self.assertEqual(c.resolve_request_emotion(None, last_brain_emotion), "sadness")

    def test_falls_back_to_emotion_when_display_emotion_is_none(self):
        last_brain_emotion = {
            "emotion": {"primary": "trust", "intensity": 0.5},
            "display_emotion": None,
        }
        self.assertEqual(c.resolve_request_emotion(None, last_brain_emotion), "trust")

    def test_falls_back_to_emotion_when_display_emotion_key_absent(self):
        # 旧経路 (display_emotion 非対応の brain): emotion は文字列形式のことがある。
        last_brain_emotion = {"emotion": "joy"}
        self.assertEqual(c.resolve_request_emotion(None, last_brain_emotion), "joy")

    def test_explicit_request_emotion_still_wins_over_display_emotion(self):
        last_brain_emotion = {"display_emotion": {"primary": "sadness", "intensity": 0.5}}
        self.assertEqual(c.resolve_request_emotion("joy", last_brain_emotion), "joy")

    def test_unmappable_display_emotion_does_not_fall_back_to_emotion(self):
        # display_emotion があればそれを使い切る (正規化不能でも emotion へは戻らない)。
        last_brain_emotion = {
            "emotion": {"primary": "anger", "intensity": 0.9},
            "display_emotion": {"primary": "neutral"},
        }
        self.assertIsNone(c.resolve_request_emotion(None, last_brain_emotion))


if __name__ == "__main__":
    unittest.main()
