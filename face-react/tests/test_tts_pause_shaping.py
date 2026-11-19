# -*- coding: utf-8 -*-
"""test_tts_pause_shaping.py — TTS 向けテキスト整形 (絵文字→。 / …→。) のテスト。

speech_text() は TTS へ送る本文 (build_tts_request_for_turn / complete_speak) の
整形入口。絵文字と三点リーダを削除ではなく「。」に変換して、TTS が自然な間
(ポーズ) として読むようにする (2026-07-13)。呼び名などは to_pause=False で従来の
削除挙動を維持する。

実行: python tests/test_tts_pause_shaping.py
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chatbot_api as c  # noqa: E402


class TestTtsPauseShaping(unittest.TestCase):
    def test_emoji_becomes_pause(self):
        self.assertEqual(c.speech_text("やったー😆✨すごいね"), "やったー。すごいね")

    def test_ellipsis_becomes_pause(self):
        self.assertEqual(c.speech_text("そうだね…うん"), "そうだね。うん")
        self.assertEqual(c.speech_text("そうだね‥‥うん"), "そうだね。うん")

    def test_ascii_ellipsis_becomes_pause(self):
        self.assertEqual(c.speech_text("え、まじ...たしかに"), "え、まじ。たしかに")

    def test_decimal_number_not_affected(self):
        self.assertEqual(c.speech_text("1.5倍だよ"), "1.5倍だよ")

    def test_emoji_after_punctuation_does_not_double(self):
        self.assertEqual(c.speech_text("すごい!😊"), "すごい!")
        self.assertEqual(c.speech_text("ほんと?😆"), "ほんと?")

    def test_emoji_after_comma_becomes_sentence_end(self):
        self.assertEqual(c.speech_text("がんばる、😊つぎいくよ"), "がんばる。つぎいくよ")

    def test_leading_emoji_stripped(self):
        self.assertEqual(c.speech_text("😊おはよう"), "おはよう")

    def test_emoji_and_ellipsis_run_collapses(self):
        self.assertEqual(c.speech_text("えへへ…😊✨そうなの"), "えへへ。そうなの")

    def test_kaomoji_still_removed_without_pause(self):
        self.assertEqual(c.speech_text("うれしい(´ω`)ね"), "うれしいね")

    def test_name_cleaning_keeps_deletion_behavior(self):
        self.assertEqual(c.speech_text("ユイ😊", to_pause=False), "ユイ")
        self.assertEqual(c.speech_text("ユイ…", to_pause=False), "ユイ")

    def test_parse_name_command_has_no_pause(self):
        self.assertEqual(c.parse_name_command("/name ユイ😊"), "ユイ")

    def test_name_up_to_15_chars_is_accepted(self):
        self.assertIsNone(c.name_rejected_reply("あ" * 15))

    def test_name_16_chars_or_more_is_rejected(self):
        # 2026-10-31 実例: 質問文を /name 付きで送って呼び名になった
        name = c.parse_name_command("/name /hair以外のコマンドはある？")
        self.assertGreater(len(name), 15)
        self.assertIn("15文字まで", c.name_rejected_reply(name))
        self.assertIn("15文字まで", c.name_rejected_reply("あ" * 16))

    def test_reserved_name_is_the_character_name(self):
        from pathlib import Path
        from character_config import FaceCharacter

        before = (c._CHARACTER_NAME, c._DEFAULT_RESERVED_VIEWER_NAMES)
        try:
            c.set_character_for_viewer_names(FaceCharacter("ユイ", "ユイ", Path("x.png"), "m", 0, {}))
            self.assertIn("ユイにとって特別な名前", c.name_rejected_reply("ユイ"))
            self.assertIn("特別な名前", c.name_rejected_reply("ゆい"))  # hiragana/katakana folded
            self.assertIsNone(c.name_rejected_reply("ハナ"))
        finally:
            c._CHARACTER_NAME, c._DEFAULT_RESERVED_VIEWER_NAMES = before


if __name__ == "__main__":
    unittest.main(verbosity=2)
