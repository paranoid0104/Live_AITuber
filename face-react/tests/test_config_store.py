"""Characterization tests for the extracted config_store module.

Captures the on-disk behavior of the TTS reading dictionary and the
prohibited (NG) terms list so the extraction out of chatbot_api.py is provably
behavior-preserving. All file I/O is redirected to a temp dir -- the real
persisted JSON files are never touched.

Also asserts the names chatbot_api re-exports (and that find_prohibited_term,
which stays in chatbot_api, still works through the moved loaders).
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config_store as cs
import chatbot_api as c


class ConfigStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self._tts_path = tmp / "tts_reading_dictionary.json"
        self._ng_path = tmp / "prohibited_terms_dictionary.json"
        self._viseme_path = tmp / "viseme_presets.json"
        # redirect both module-global paths and reset caches
        self._orig_tts = cs.TTS_READING_DICTIONARY_PATH
        self._orig_ng = cs.PROHIBITED_TERMS_DICTIONARY_PATH
        self._orig_viseme_path = cs.VISEME_PRESETS_PATH
        self._orig_viseme_presets = {k: dict(v) for k, v in cs.VISEME_PRESETS.items()}
        cs.TTS_READING_DICTIONARY_PATH = self._tts_path
        cs.PROHIBITED_TERMS_DICTIONARY_PATH = self._ng_path
        cs.VISEME_PRESETS_PATH = self._viseme_path
        cs._TTS_READING_DICTIONARY_CACHE = None
        cs._PROHIBITED_TERMS_DICTIONARY_CACHE = None

    def tearDown(self):
        cs.TTS_READING_DICTIONARY_PATH = self._orig_tts
        cs.PROHIBITED_TERMS_DICTIONARY_PATH = self._orig_ng
        cs.VISEME_PRESETS_PATH = self._orig_viseme_path
        cs.VISEME_PRESETS.clear()
        cs.VISEME_PRESETS.update(self._orig_viseme_presets)
        cs.VISEME_PRESETS_BY_EMOTION.clear()
        cs._TTS_READING_DICTIONARY_CACHE = None
        cs._PROHIBITED_TERMS_DICTIONARY_CACHE = None
        self._tmp.cleanup()

    # --- re-export surface ---
    def test_reexported_from_chatbot_api(self):
        for name in (
            "load_tts_reading_dictionary",
            "apply_tts_reading_dictionary",
            "tts_reading_dictionary_payload",
            "save_tts_reading_dictionary",
            "normalize_prohibited_term",
            "load_prohibited_terms_dictionary",
            "prohibited_terms_dictionary_payload",
            "save_prohibited_terms_dictionary",
            "PROHIBITED_TERMS_REPLY",
        ):
            self.assertIs(getattr(c, name), getattr(cs, name), name)

    # --- TTS reading dictionary ---
    def test_tts_missing_file_returns_empty(self):
        self.assertEqual(cs.load_tts_reading_dictionary(), [])

    def test_tts_roundtrip_and_longest_source_first(self):
        cs.save_tts_reading_dictionary({"花": "はな", "花ちゃん": "はなちゃん", "AI": "エーアイ"})
        entries = cs.load_tts_reading_dictionary()
        # sorted by source length, descending
        lengths = [len(src) for src, _ in entries]
        self.assertEqual(lengths, sorted(lengths, reverse=True))
        self.assertEqual(dict(entries), {"花": "はな", "花ちゃん": "はなちゃん", "AI": "エーアイ"})

    def test_tts_apply_replaces(self):
        cs.save_tts_reading_dictionary({"AI": "エーアイ"})
        self.assertEqual(cs.apply_tts_reading_dictionary("AIです"), "エーアイです")

    def test_tts_regex_fallback_on_malformed_json(self):
        # trailing comma -> json.loads fails -> regex pair extraction
        self._tts_path.write_text('{"花":"はな", "AI":"エーアイ",}', encoding="utf-8")
        cs._TTS_READING_DICTIONARY_CACHE = None
        self.assertEqual(dict(cs.load_tts_reading_dictionary()), {"花": "はな", "AI": "エーアイ"})

    def test_tts_save_skips_blank_entries(self):
        cs.save_tts_reading_dictionary({"  ": "x", "花": "  ", "AI": "エーアイ"})
        self.assertEqual(dict(cs.load_tts_reading_dictionary()), {"AI": "エーアイ"})

    def test_shipped_reading_dictionary_is_empty_and_loadable(self):
        shipped = Path(__file__).resolve().parents[1] / "tts_reading_dictionary.json"
        cs.TTS_READING_DICTIONARY_PATH = shipped
        cs._TTS_READING_DICTIONARY_CACHE = None
        self.assertEqual(json.loads(shipped.read_text(encoding="utf-8")), {})
        self.assertEqual(cs.load_tts_reading_dictionary(), [])

    def test_shipped_prohibited_dictionary_loads(self):
        shipped = Path(__file__).resolve().parents[1] / "prohibited_terms_dictionary.json"
        cs.PROHIBITED_TERMS_DICTIONARY_PATH = shipped
        cs._PROHIBITED_TERMS_DICTIONARY_CACHE = None
        self.assertTrue(cs.load_prohibited_terms_dictionary())

    # --- emotion TTS style comes from the character, never from disk ---
    def test_emotion_tts_style_configured_from_character(self):
        cfg = cs.configure_emotion_tts_style("yui_sbv2", {"joy": "Happy", "anger": None}, 3)
        self.assertIs(cs.load_emotion_tts_style_config(), cfg)
        self.assertTrue(cfg["enabled"])
        self.assertEqual(cfg["model_name"], "yui_sbv2")
        self.assertEqual(cfg["style_map"], {"joy": "Happy", "anger": None})
        self.assertEqual(cfg["mode_override"], {})
        self.assertEqual(cfg["weight"], {"base": 0.6, "per_intensity": 0.9, "max": 2.0})
        params = c.emotion_tts_params({"emotion": {"primary": "joy", "intensity": 1.0}})
        self.assertEqual(params, {"model_name": "yui_sbv2", "speaker_id": 3, "style": "Happy", "style_weight": 1.5})
        self.assertEqual(c.emotion_tts_params({"emotion": {"primary": "anger", "intensity": 1.0}}),
                         {"model_name": "yui_sbv2", "speaker_id": 3})

    # --- prohibited terms ---
    def test_ng_missing_file_returns_empty(self):
        self.assertEqual(cs.load_prohibited_terms_dictionary(), [])

    def test_ng_roundtrip_longest_first(self):
        cs.save_prohibited_terms_dictionary(["ab", "abcd", "abc"])
        self.assertEqual(cs.load_prohibited_terms_dictionary(), ["abcd", "abc", "ab"])

    def test_ng_accepts_dict_keys(self):
        self._ng_path.write_text(json.dumps({"foo": 1, "barbar": 1}), encoding="utf-8")
        cs._PROHIBITED_TERMS_DICTIONARY_CACHE = None
        self.assertEqual(cs.load_prohibited_terms_dictionary(), ["barbar", "foo"])

    def test_normalize_prohibited_term(self):
        # full-width letters -> NFKC ascii, casefold, strip
        self.assertEqual(cs.normalize_prohibited_term("  ＡＢ  "), "ab")
        self.assertEqual(cs.normalize_prohibited_term("ABC"), "abc")

    def test_payload_shape(self):
        cs.save_prohibited_terms_dictionary(["foo"])
        payload = cs.prohibited_terms_dictionary_payload()
        self.assertEqual(payload["terms"], ["foo"])
        self.assertEqual(payload["reply"], cs.PROHIBITED_TERMS_REPLY)
        self.assertEqual(payload["path"], str(self._ng_path))

    # --- viseme presets (moved into config_store) ---
    def test_normalize_viseme_presets_clamps_rounds_fills(self):
        # out-of-range aaa for "あ" gets clamped to its limit; missing keys fall
        # back to the current preset defaults; all 6 visemes present.
        out = cs.normalize_viseme_presets({"あ": {"aaa": 9999.0}})
        self.assertEqual(set(out), set(cs.VISEME_ORDER))
        self.assertEqual(out["あ"]["aaa"], cs.LIPSYNC_PARAM_LIMITS["aaa"][1])  # 120.0
        # untouched keys keep the default values for that viseme
        self.assertEqual(out["あ"]["eee"], cs.VISEME_PRESETS["あ"]["eee"])
        # every preset only has the 4 known param keys
        for params in out.values():
            self.assertEqual(set(params), set(cs.LIPSYNC_PRESET_PARAM_KEYS))

    def test_reexported_preset_helpers(self):
        for name in ("VISEME_PRESETS", "VISEME_ORDER", "normalize_viseme_presets", "save_viseme_presets"):
            self.assertIs(getattr(c, name), getattr(cs, name), name)

    def test_normalize_viseme_presets_custom_fallback(self):
        fallback = {v: dict(cs.VISEME_PRESETS[v]) for v in cs.VISEME_ORDER}
        fallback["あ"]["aaa"] = 42.0
        out = cs.normalize_viseme_presets({}, fallback=fallback)
        self.assertEqual(out["あ"]["aaa"], 42.0)

    def test_resolve_viseme_presets_falls_back_to_default(self):
        cs.VISEME_PRESETS_BY_EMOTION.clear()
        self.assertIs(cs.resolve_viseme_presets(None), cs.VISEME_PRESETS)
        self.assertIs(cs.resolve_viseme_presets("joy"), cs.VISEME_PRESETS)

    def test_resolve_viseme_presets_returns_emotion_table(self):
        cs.VISEME_PRESETS_BY_EMOTION.clear()
        custom = cs.normalize_viseme_presets({"あ": {"aaa": 7.0}})
        cs.VISEME_PRESETS_BY_EMOTION["joy"] = custom
        self.assertIs(cs.resolve_viseme_presets("joy"), custom)
        self.assertIs(cs.resolve_viseme_presets("fear"), cs.VISEME_PRESETS)

    def test_save_and_load_viseme_presets_roundtrip_emotions(self):
        custom_default = cs.normalize_viseme_presets({"あ": {"aaa": 5.0}})
        joy_table = cs.normalize_viseme_presets({"あ": {"aaa": 50.0}}, fallback=custom_default)
        cs.save_viseme_presets(custom_default, {"joy": joy_table})

        raw = json.loads(cs.VISEME_PRESETS_PATH.read_text(encoding="utf-8"))
        self.assertEqual(raw["visemes"]["あ"]["aaa"], 5.0)
        self.assertEqual(raw["emotions"]["joy"]["あ"]["aaa"], 50.0)

        cs.VISEME_PRESETS_BY_EMOTION.clear()
        cs.load_saved_viseme_presets()
        self.assertEqual(cs.VISEME_PRESETS_BY_EMOTION["joy"]["あ"]["aaa"], 50.0)
        self.assertNotIn("fear", cs.VISEME_PRESETS_BY_EMOTION)

    def test_plutchik_emotions_order(self):
        self.assertEqual(
            cs.PLUTCHIK_EMOTIONS,
            ("joy", "sadness", "anger", "disgust", "surprise", "fear", "trust", "anticipation"),
        )

    # --- find_prohibited_term stays in chatbot_api but uses moved loaders ---
    def test_find_prohibited_term_through_chatbot_api(self):
        cs.save_prohibited_terms_dictionary(["禁止語"])
        self.assertEqual(c.find_prohibited_term("これは禁止語を含む"), "禁止語")
        self.assertIsNone(c.find_prohibited_term("無害なテキスト"))
        self.assertIsNone(c.find_prohibited_term(""))


class SettingsSourceTests(unittest.TestCase):
    def test_shipped_default_is_read_until_something_is_saved(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(cs, "SETTINGS_DIR", Path(tmp)):
            path = Path(tmp) / "prohibited_terms_dictionary.json"
            shipped = Path(cs.__file__).with_name(path.name)
            self.assertEqual(cs.settings_source(path), shipped)
            with mock.patch.object(cs, "PROHIBITED_TERMS_DICTIONARY_PATH", path):
                before = shipped.read_bytes()
                cs._PROHIBITED_TERMS_DICTIONARY_CACHE = None
                self.assertEqual(sorted(cs.load_prohibited_terms_dictionary()), sorted(json.loads(before)))
                cs.save_prohibited_terms_dictionary(["テスト"])
                self.assertEqual(cs.settings_source(path), path)
                self.assertEqual(cs.load_prohibited_terms_dictionary(), ["テスト"])
                self.assertEqual(shipped.read_bytes(), before)
            cs._PROHIBITED_TERMS_DICTIONARY_CACHE = None
            self.assertEqual(cs.settings_source(Path(tmp) / "sub" / "x.json").name, "x.json")


if __name__ == "__main__":
    unittest.main()
