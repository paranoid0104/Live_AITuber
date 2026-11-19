"""TTS 読み提案 承認キュー (config_store) のテスト。

tts_reading_suggestions.jsonl の集約 (語ごとに最新へ) / 辞書登録済み除外 /
却下リスト除外 / 壊れた行への耐性 / 承認・却下の永続化 / 承認バリデーションを
固定する。全ての I/O は temp dir + 環境変数オーバーライドへリダイレクトし、
実ファイルには触らない。

直接実行:
    .venv\\Scripts\\python.exe tests\\test_reading_suggestions.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config_store as cs


class ReadingSuggestionsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        tmp = Path(self._tmp.name)
        self._tts_path = tmp / "tts_reading_dictionary.json"
        self._suggestions_path = tmp / "tts_reading_suggestions.jsonl"
        self._ignore_path = tmp / "tts_reading_ignore.json"

        self._orig_tts = cs.TTS_READING_DICTIONARY_PATH
        self._orig_suggestions = cs.TTS_READING_SUGGESTIONS_PATH
        self._orig_ignore = cs.TTS_READING_IGNORE_PATH
        cs.TTS_READING_DICTIONARY_PATH = self._tts_path
        cs.TTS_READING_SUGGESTIONS_PATH = self._suggestions_path
        cs.TTS_READING_IGNORE_PATH = self._ignore_path
        cs._TTS_READING_DICTIONARY_CACHE = None
        cs._TTS_READING_IGNORE_CACHE = None

    def tearDown(self):
        cs.TTS_READING_DICTIONARY_PATH = self._orig_tts
        cs.TTS_READING_SUGGESTIONS_PATH = self._orig_suggestions
        cs.TTS_READING_IGNORE_PATH = self._orig_ignore
        cs._TTS_READING_DICTIONARY_CACHE = None
        cs._TTS_READING_IGNORE_CACHE = None
        self._tmp.cleanup()

    def _write_jsonl(self, lines: list[str]) -> None:
        self._suggestions_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # --- load: missing file / empty ---
    def test_missing_file_returns_empty(self):
        self.assertEqual(cs.load_tts_reading_suggestions(), [])

    # --- aggregation: latest entry per word wins ---
    def test_aggregates_to_latest_per_word(self):
        self._write_jsonl([
            json.dumps({"word": "RTX", "reading": "ラスタ", "method": "g2p_en", "ts": "2026-07-14T10:00:00+09:00"}),
            json.dumps({"word": "RTX", "reading": "アールティーエックス", "method": "acronym", "ts": "2026-07-14T10:05:00+09:00"}),
        ])
        suggestions = cs.load_tts_reading_suggestions()
        self.assertEqual(len(suggestions), 1)
        self.assertEqual(suggestions[0]["word"], "RTX")
        self.assertEqual(suggestions[0]["reading"], "アールティーエックス")
        self.assertEqual(suggestions[0]["method"], "acronym")

    def test_sorted_newest_first(self):
        self._write_jsonl([
            json.dumps({"word": "old", "reading": "オールド", "method": "g2p_en", "ts": "2026-07-01T00:00:00+09:00"}),
            json.dumps({"word": "new", "reading": "ニュー", "method": "g2p_en", "ts": "2026-07-14T00:00:00+09:00"}),
        ])
        suggestions = cs.load_tts_reading_suggestions()
        self.assertEqual([s["word"] for s in suggestions], ["new", "old"])

    # --- exclusion: already in manual dictionary ---
    def test_excludes_words_already_in_dictionary(self):
        self._write_jsonl([
            json.dumps({"word": "AI", "reading": "エーアイ", "method": "acronym", "ts": "2026-07-14T00:00:00+09:00"}),
            json.dumps({"word": "花", "reading": "はな", "method": "sudachi", "ts": "2026-07-14T00:00:01+09:00"}),
        ])
        cs.save_tts_reading_dictionary({"AI": "エーアイ"})
        suggestions = cs.load_tts_reading_suggestions()
        self.assertEqual([s["word"] for s in suggestions], ["花"])

    # --- exclusion: rejected (ignore list) ---
    def test_excludes_ignored_words(self):
        self._write_jsonl([
            json.dumps({"word": "foo", "reading": "", "method": "unresolved", "ts": "2026-07-14T00:00:00+09:00"}),
            json.dumps({"word": "bar", "reading": "バー", "method": "g2p_en", "ts": "2026-07-14T00:00:01+09:00"}),
        ])
        cs.add_tts_reading_ignore("foo")
        suggestions = cs.load_tts_reading_suggestions()
        self.assertEqual([s["word"] for s in suggestions], ["bar"])

    # --- resilience: bad lines skipped ---
    def test_bad_lines_are_skipped(self):
        self._write_jsonl([
            "not json at all {{{",
            json.dumps(["not", "a", "dict"]),
            json.dumps({"reading": "no word key", "method": "g2p_en", "ts": "2026-07-14T00:00:00+09:00"}),
            "",
            json.dumps({"word": "ok", "reading": "オーケー", "method": "acronym", "ts": "2026-07-14T00:00:02+09:00"}),
        ])
        suggestions = cs.load_tts_reading_suggestions()
        self.assertEqual([s["word"] for s in suggestions], ["ok"])

    # --- resolve: approve merges into dictionary ---
    def test_approve_merges_into_dictionary(self):
        self._write_jsonl([
            json.dumps({"word": "RTX", "reading": "アールティーエックス", "method": "acronym", "ts": "2026-07-14T00:00:00+09:00"}),
        ])
        remaining = cs.resolve_tts_reading_suggestion("RTX", "アールティーエックス", "approve")
        self.assertEqual(dict(cs.load_tts_reading_dictionary()), {"RTX": "アールティーエックス"})
        self.assertEqual(remaining, [])  # now excluded because it's in the dictionary

    def test_approve_works_even_if_word_not_in_jsonl(self):
        # jsonl は空でも、手動で word/reading を指定して承認できる。
        cs.resolve_tts_reading_suggestion("独自語", "どくじご", "approve")
        self.assertEqual(dict(cs.load_tts_reading_dictionary()), {"独自語": "どくじご"})

    # --- resolve: reject adds to ignore list ---
    def test_reject_adds_to_ignore_list(self):
        self._write_jsonl([
            json.dumps({"word": "noise", "reading": "", "method": "unresolved", "ts": "2026-07-14T00:00:00+09:00"}),
        ])
        remaining = cs.resolve_tts_reading_suggestion("noise", "", "reject")
        self.assertIn("noise", cs.load_tts_reading_ignore())
        self.assertEqual(remaining, [])

    def test_reject_works_even_if_word_not_in_jsonl(self):
        cs.resolve_tts_reading_suggestion("未出現語", "", "reject")
        self.assertIn("未出現語", cs.load_tts_reading_ignore())

    # --- resolve: validation ---
    def test_approve_requires_non_empty_reading(self):
        with self.assertRaises(ValueError):
            cs.resolve_tts_reading_suggestion("word", "", "approve")

    def test_unknown_action_raises(self):
        with self.assertRaises(ValueError):
            cs.resolve_tts_reading_suggestion("word", "reading", "delete")


if __name__ == "__main__":
    unittest.main()
