"""Characterization tests for the extracted lipsync module."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chatbot_api as c
import lipsync as lp


class LipsyncModuleTests(unittest.TestCase):
    def test_reexported_from_chatbot_api(self):
        for name in (
            "IDLE_NORMAL_MOUTH_PARAMS",
            "build_audio_only_timeline",
            "build_viseme_timeline",
            "extract_viseme_units_from_text",
            "should_use_idle_avatar_for_viseme",
            "sync_time_to_session_fps",
            "timeline_item_at_time",
        ):
            self.assertIs(getattr(c, name), getattr(lp, name), name)

    def test_nasal_open_allophone(self):
        # Velar and pause contexts still get detected.
        for nxt in ("k", "g", "ky", "gy", None, "pau", "sil"):
            self.assertTrue(lp.is_open_nasal_phoneme_context(nxt), nxt)
        # Bilabial, alveolar, and vowel contexts stay closed.
        for nxt in ("m", "p", "b", "t", "n", "s", "a", "o"):
            self.assertFalse(lp.is_open_nasal_phoneme_context(nxt), nxt)

        # "nasal_open" renders half-open toward あ (NASAL_OPEN_BLEND); plain "nasal" stays closed ん.
        closed = lp.VISEME_PRESETS["\u3093"]
        half_open = lp.lerp_params(closed, lp.VISEME_PRESETS["あ"], lp.NASAL_OPEN_BLEND)
        self.assertEqual(lp.nasal_open_params(), half_open)
        self.assertNotEqual(half_open, closed)

        units = lp.build_timeline_units(
            [
                {"name": "\u3093", "source": "nasal_open"},
                {"name": "\u3093", "source": "nasal"},
            ]
        )
        self.assertEqual(units[0]["params"], half_open)
        self.assertEqual(units[1]["params"], closed)

        # End to end: word-final N and N before k/g are open; N before t/d stays closed.
        def sources(text):
            return [u["source"] for u in lp.extract_viseme_units_from_text(text) if u["name"] == "ん"]

        self.assertEqual(sources("さん"), ["nasal_open"])  # sa-N (word-final)
        self.assertEqual(sources("げんき"), ["nasal_open"])  # ge-N-ki (before k)
        self.assertEqual(sources("なんだ"), ["nasal"])  # na-N-da (before d)

    def test_no_emotion_jitter(self):
        # 感情ゆれ (±0.1) は 2026-09-22 に撤去。口形はプリセット値そのまま。
        self.assertFalse(hasattr(lp, "apply_dynamic_lipsync_params"))
        self.assertFalse(hasattr(c, "current_lipsync_dynamic_range"))

    def test_bilabial_detection_and_closure(self):
        self.assertTrue(lp.is_bilabial_phoneme("m"))
        self.assertTrue(lp.is_bilabial_phoneme("by"))
        self.assertFalse(lp.is_bilabial_phoneme("k"))
        self.assertFalse(lp.is_bilabial_phoneme("N"))
        self.assertEqual(lp.bilabial_closure_source("m"), ("bilabial_m", lp.BILABIAL_M_CLOSURE_MS))
        self.assertEqual(lp.bilabial_closure_source("p"), ("bilabial_pb", lp.BILABIAL_PB_CLOSURE_MS))

    def test_should_use_idle_avatar_is_noop_false(self):
        self.assertFalse(lp.should_use_idle_avatar_for_viseme("\u3093"))

    def test_sync_time_keeps_continuous_time(self):
        self.assertEqual(lp.sync_time_to_session_fps(0.137, 20), 0.137)
        self.assertEqual(lp.sync_time_to_session_fps(-1.0, 20), 0.0)
        self.assertEqual(lp.sync_time_to_session_fps(0.5, 0), 0.5)

    def test_speech_request_models_accept_high_fps(self):
        self.assertEqual(c.SpeechSessionRequest(text="hello", audio_path="speech.wav").fps, 30)
        self.assertEqual(c.ChatSpeakRequest(text="hello").fps, 30)
        self.assertEqual(c.SpeechSessionRequest(text="hello", audio_path="speech.wav", fps=60).fps, 60)
        self.assertEqual(c.ChatSpeakRequest(text="hello", fps=60).fps, 60)

    def test_audio_only_timeline_uses_neutral_mouth(self):
        tl = lp.build_audio_only_timeline(1000.0)
        self.assertEqual(len(tl), 1)
        self.assertEqual(tl[0]["params"], dict(lp.IDLE_NORMAL_MOUTH_PARAMS))
        self.assertEqual(tl[0]["end_ms"], 1000.0)


if __name__ == "__main__":
    unittest.main()
