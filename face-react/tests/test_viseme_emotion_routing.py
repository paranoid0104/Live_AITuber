"""Tests for emotion-label resolution used to pick viseme presets per turn."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chatbot_api as c


class ResolveRequestEmotionTests(unittest.TestCase):
    def test_prefers_explicit_plutchik_emotion(self):
        self.assertEqual(c.resolve_request_emotion("joy", {"emotion": "fear"}), "joy")

    def test_ignores_non_plutchik_explicit_emotion(self):
        self.assertEqual(c.resolve_request_emotion("default", {"emotion": "fear"}), "fear")

    def test_falls_back_to_last_brain_emotion(self):
        self.assertEqual(c.resolve_request_emotion(None, {"emotion": "trust"}), "trust")

    def test_ignores_unknown_last_brain_emotion(self):
        self.assertIsNone(c.resolve_request_emotion(None, {"emotion": "confused"}))

    def test_returns_none_when_nothing_known(self):
        self.assertIsNone(c.resolve_request_emotion(None, None))
        self.assertIsNone(c.resolve_request_emotion("default", None))

    def test_normalizes_brain_labels_to_plutchik(self):
        self.assertEqual(c.resolve_request_emotion("anger_serious", None), "anger")
        self.assertEqual(c.resolve_request_emotion("curiosity", None), "anticipation")

    def test_unmappable_brain_labels_fall_back_to_default(self):
        self.assertIsNone(c.resolve_request_emotion("embarrassment", None))
        self.assertIsNone(c.resolve_request_emotion("neutral", None))

    def test_falls_back_to_dict_form_last_brain_emotion(self):
        # /api/chat 経由の last_brain_emotion["emotion"] は {primary, intensity, ...} の dict
        self.assertEqual(
            c.resolve_request_emotion(None, {"emotion": {"primary": "fear", "intensity": 0.6}}),
            "fear",
        )
        self.assertEqual(
            c.resolve_request_emotion("default", {"emotion": {"primary": "anger_serious"}}),
            "anger",
        )
        self.assertIsNone(c.resolve_request_emotion(None, {"emotion": {"primary": "neutral"}}))

    def test_plutchik_emotions_matches_emotion_idle_profiles(self):
        self.assertEqual(set(c.PLUTCHIK_EMOTIONS), set(c.EMOTION_IDLE_PROFILES))


if __name__ == "__main__":
    unittest.main()
