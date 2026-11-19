"""reading_normalizer (TTS 読み正規化) のテスト。

手動読み辞書の後段で動く 2 レイヤー (英語→カタカナ / 漢字読み解決) の
挙動を固定する。変換ログ (tts_reading_suggestions.jsonl) は temp dir に
リダイレクトし、実ファイルには触らない。

依存 (sudachipy / alkana / g2p_en) が入った venv での直接実行を想定:
    .venv\\Scripts\\python.exe tests\\test_reading_normalizer.py
"""

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import reading_normalizer as rn

_KATAKANA_RE = re.compile(r"[ァ-ヶー]")


@unittest.skipUnless(rn.NORMALIZER_AVAILABLE, "normalizer deps not installed")
class ReadingNormalizerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_suggestions_path = rn.SUGGESTIONS_PATH
        rn.SUGGESTIONS_PATH = Path(self._tmp.name) / "tts_reading_suggestions.jsonl"
        self._orig_logged = set(rn._LOGGED_WORDS)
        rn._LOGGED_WORDS.clear()

    def tearDown(self):
        rn.SUGGESTIONS_PATH = self._orig_suggestions_path
        rn._LOGGED_WORDS.clear()
        rn._LOGGED_WORDS.update(self._orig_logged)
        self._tmp.cleanup()

    def _suggestions(self) -> list[dict]:
        if not rn.SUGGESTIONS_PATH.exists():
            return []
        return [
            json.loads(line)
            for line in rn.SUGGESTIONS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    # --- Layer B: 英語 → カタカナ ---
    def test_alkana_hit_english_word(self):
        out = rn.normalize_reading("computerを買った")
        self.assertNotIn("computer", out)
        self.assertTrue(_KATAKANA_RE.search(out))
        self.assertIn("コンピューター", out)
        methods = {e["word"]: e["method"] for e in self._suggestions()}
        self.assertEqual(methods.get("computer"), "alkana")

    def test_acronym_rtx(self):
        out = rn.normalize_reading("RTXは強い")
        self.assertIn("アールティーエックス", out)
        methods = {e["word"]: e["method"] for e in self._suggestions()}
        self.assertEqual(methods.get("RTX"), "acronym")

    def test_acronym_keeps_digits(self):
        # "RTX5070" は "RTX" + "5070" にトークン化され、数字は無変換のまま。
        out = rn.normalize_reading("RTX5070で推論する")
        self.assertIn("アールティーエックス5070", out)

    def test_g2p_fallback_returns_katakana(self):
        # "gizmo" は alkana 未収録 (setUp 前提を確認済み) → g2p_en フォールバック。
        self.assertIsNone(rn.alkana.get_kana("gizmo"))
        out = rn.normalize_reading("そのgizmoを見せて")
        self.assertNotIn("gizmo", out)
        self.assertTrue(_KATAKANA_RE.search(out))
        methods = {e["word"]: e["method"] for e in self._suggestions()}
        self.assertEqual(methods.get("gizmo"), "g2p_en")

    # --- Layer A: 漢字読み解決 ---
    def test_proper_noun_kanji_converted(self):
        # 月読ミナ (架空の名前): Sudachi full 辞書では固有名詞 (ツクヨミミナ)、
        # pyopenjtalk 単体読みは別の読みに誤読しうる代表例。
        out = rn.normalize_reading("月読ミナの配信")
        self.assertIn("ツクヨミミナ", out)
        self.assertNotIn("月読", out)
        methods = {e["word"]: e["method"] for e in self._suggestions()}
        self.assertEqual(methods.get("月読"), "sudachi")

    def test_common_words_untouched_when_openjtalk_agrees(self):
        # 今日 (キョウ vs キョー) / 学校 (ガッコウ vs ガッコー) は長音ゆらぎを
        # 吸収すると一致 → pyopenjtalk のアクセント処理を保つため無変換。
        text = "今日は学校に行く"
        self.assertEqual(rn.normalize_reading(text), text)

    def test_kana_normalize_leniency(self):
        self.assertEqual(rn._kana_normalize("キョウ"), rn._kana_normalize("キョー"))
        self.assertEqual(rn._kana_normalize("ガッコウ"), rn._kana_normalize("ガッコー"))
        self.assertEqual(rn._kana_normalize("ヅラ"), rn._kana_normalize("ズラ"))
        self.assertEqual(rn._kana_normalize("チヂミ"), rn._kana_normalize("チジミ"))
        self.assertNotEqual(rn._kana_normalize("ホウショウ"), rn._kana_normalize("タカラカネ"))

    # --- 頑健性 ---
    def test_emoji_kaomoji_passthrough(self):
        text = "こんにちは😀 (´・ω・`) ｷﾀ━━━(ﾟ∀ﾟ)━━━!!"
        out = rn.normalize_reading(text)
        self.assertIsInstance(out, str)
        self.assertIn("😀", out)
        self.assertIn("(´・ω・`)", out)

    def test_empty_and_plain_text(self):
        self.assertEqual(rn.normalize_reading(""), "")
        self.assertEqual(rn.normalize_reading("ひらがなとカタカナのみ"), "ひらがなとカタカナのみ")

    def test_suggestion_log_dedupes_per_process(self):
        rn.normalize_reading("RTXとRTX")
        rn.normalize_reading("RTXふたたび")
        words = [e["word"] for e in self._suggestions()]
        self.assertEqual(words.count("RTX"), 1)

    def test_log_failure_does_not_break_normalization(self):
        # 書き込み不能なパスを指しても変換自体は成功する。
        rn.SUGGESTIONS_PATH = Path(self._tmp.name) / "no_such_dir" / "x.jsonl"
        out = rn.normalize_reading("RTXは強い")
        self.assertIn("アールティーエックス", out)


class AvailabilityFlagTests(unittest.TestCase):
    def test_identity_when_unavailable(self):
        # 依存欠落時の相当: フラグを落とすと恒等関数になる。
        orig = rn.NORMALIZER_AVAILABLE
        rn.NORMALIZER_AVAILABLE = False
        try:
            text = "RTX5070とcomputerと月読ミナ"
            self.assertEqual(rn.normalize_reading(text), text)
        finally:
            rn.NORMALIZER_AVAILABLE = orig


if __name__ == "__main__":
    unittest.main(verbosity=2)
