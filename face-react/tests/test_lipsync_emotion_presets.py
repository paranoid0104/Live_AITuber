"""Tests for emotion-specific viseme preset selection in lipsync timeline building."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config_store as cs
import lipsync as lp


class LipsyncEmotionPresetTests(unittest.TestCase):
    def setUp(self):
        cs.VISEME_PRESETS_BY_EMOTION.clear()

    def tearDown(self):
        cs.VISEME_PRESETS_BY_EMOTION.clear()

    def test_build_timeline_units_uses_given_presets(self):
        custom = cs.normalize_viseme_presets({"あ": {"aaa": 77.0}})
        units = lp.build_timeline_units([{"name": "あ", "source": "vowel"}], custom)
        self.assertEqual(units[0]["params"]["aaa"], 77.0)

    def test_build_timeline_units_defaults_to_global_presets(self):
        units = lp.build_timeline_units([{"name": "あ", "source": "vowel"}])
        self.assertEqual(units[0]["params"], cs.VISEME_PRESETS["あ"])

    def test_nasal_open_params_uses_given_presets(self):
        custom = cs.normalize_viseme_presets({"ん": {"aaa": 12.0}, "あ": {"aaa": 22.0}})
        self.assertAlmostEqual(lp.nasal_open_params(custom)["aaa"], 12.0 + (22.0 - 12.0) * lp.NASAL_OPEN_BLEND)

    def test_build_viseme_timeline_uses_emotion_presets(self):
        joy_table = cs.normalize_viseme_presets({"あ": {"aaa": 99.0}})
        cs.VISEME_PRESETS_BY_EMOTION["joy"] = joy_table
        timeline = lp.build_viseme_timeline(text="あ", duration_ms=500.0, emotion="joy")
        self.assertTrue(any(item["params"].get("aaa") == 99.0 for item in timeline))

    def test_build_viseme_timeline_falls_back_when_emotion_unset(self):
        timeline_default = lp.build_viseme_timeline(text="あ", duration_ms=500.0)
        timeline_unknown_emotion = lp.build_viseme_timeline(text="あ", duration_ms=500.0, emotion="fear")
        self.assertEqual(timeline_default[0]["params"], timeline_unknown_emotion[0]["params"])


if __name__ == "__main__":
    unittest.main()
