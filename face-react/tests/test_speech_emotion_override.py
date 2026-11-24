"""brain の display_emotion を TTS スタイルと発話の表情に使う優先順位のテスト。

ChatbotPortraitServer は LivePortraitInferencer 等の重いモデルをロードするため
インスタンス化せず、chatbot_api モジュールの関数を直接テストする。
"""

import sys
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chatbot_api as c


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
