# -*- coding: utf-8 -*-
"""test_tts_chunk_splitting.py — TTS チャンク分割の境界と記号チャンク排除のテスト。

分割を空白込みの文字数で行っていたため、実際は 22 文字以内の文が機械分割され、
末尾に「〜」だけのチャンクが生まれていた。単独の「〜」は Style-Bert-VITS2 で
ダッシュ音素 1 個に潰れ、0.2 秒の大音量ノイズになって語尾に付く (2026-08-15)。

実行: python tests/test_tts_chunk_splitting.py
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chatbot_api as c  # noqa: E402


class TestPronounceableText(unittest.TestCase):
    def test_symbol_only_chunks_are_not_pronounceable(self):
        for text in ("〜", "ー", "～", "~", "!?", "、。", "-", "・"):
            self.assertFalse(c.has_pronounceable_text(text), text)

    def test_normal_text_is_pronounceable(self):
        for text in ("な〜", "あ", "ン", "花", "Hana", "５"):
            self.assertTrue(c.has_pronounceable_text(text), text)

    def test_empty_is_not_pronounceable(self):
        self.assertFalse(c.has_pronounceable_text(""))


class TestTtsTextForSplit(unittest.TestCase):
    def test_spaces_are_removed_but_period_kept(self):
        self.assertEqual(
            c.tts_text_for_split("全然知らないんだよね 教えてくれると嬉しいな〜"),
            "全然知らないんだよね教えてくれると嬉しいな〜",
        )
        self.assertEqual(c.tts_text_for_split("そうだね。うん"), "そうだね。うん")

    def test_tts_text_still_drops_period_and_spaces(self):
        self.assertEqual(c.tts_text("そうだね。 うん"), "そうだねうん")


class TestSplitEvenly(unittest.TestCase):
    def test_no_short_leftover(self):
        # 22 文字ずつ切ると端数が 1 文字になる長さでも、均等に割る。
        self.assertEqual(c.split_evenly("あ" * 23, 22), ["あ" * 12, "あ" * 11])

    def test_pieces_fit_max_chars_and_keep_order(self):
        for length in range(1, 120):
            text = "".join(chr(ord("ア") + index % 70) for index in range(length))
            pieces = c.split_evenly(text, 22)
            self.assertEqual("".join(pieces), text, length)
            self.assertTrue(all(0 < len(piece) <= 22 for piece in pieces), length)
            if len(pieces) > 1:
                # 端数だけが極端に短くならない (最短でも最長の半分以上)。
                self.assertGreaterEqual(min(map(len, pieces)) * 2, max(map(len, pieces)), length)

    def test_empty(self):
        self.assertEqual(c.split_evenly("", 22), [])


class TestSplitTtsText(unittest.TestCase):
    def test_22_chars_with_space_stays_single_chunk(self):
        text = c.tts_text_for_split("全然知らないんだよね 教えてくれると嬉しいな〜")
        self.assertEqual(len(text), 22)
        self.assertEqual(c.split_tts_text(text), [text])

    def test_long_text_is_still_split(self):
        text = "あ" * 50
        chunks = c.split_tts_text(text)
        self.assertEqual(len(chunks), 3)
        self.assertEqual("".join(chunks), text)
        self.assertTrue(all(len(chunk) <= 22 for chunk in chunks))

    def test_leftover_is_merged_with_following_unit(self):
        # 機械分割の残りは、後続の句読点ユニットと合流して 1 チャンクになる。
        chunks = c.split_tts_text("あ" * 22 + "、ね")
        self.assertEqual(chunks, ["あ" * 12, "あ" * 10 + "、ね"])

    def test_irodori_keeps_sentences_whole(self):
        from types import SimpleNamespace
        from unittest import mock

        text = "今日はね、すごく天気が良くて、散歩に行きたい気分なんだよね"
        for engine, whole in (("irodori", True), ("style_bert", False)):
            spoken = []
            me = SimpleNamespace(tts_engine=engine, synthesize_tts_chunk=lambda _r, t: spoken.append(t) or b"")
            me.synthesize_tts_reliable_chunks = lambda *a: c.ChatbotPortraitServer.synthesize_tts_reliable_chunks(me, *a)
            with mock.patch.object(c, "tts_audio_looks_missing", lambda *_: True):
                me.synthesize_tts_reliable_chunks(None, text)
            self.assertEqual(spoken == [text], whole, engine)

    def test_split_by_punctuation(self):
        self.assertEqual(
            c.split_tts_text("ねえ、聞いてよ。今日はね、すごく良い天気だったんだよ。"),
            ["ねえ、聞いてよ。", "今日はね、すごく良い天気だったんだよ。"],
        )


class TestChunkPipeline(unittest.TestCase):
    """synthesize_tts のチャンク組み立て (1927-1929 行) と同じ手順を通す。"""

    def build(self, text: str) -> list[str]:
        for_split = c.tts_text_for_split(text)
        chunks = [chunk.replace("。", "") for chunk in c.split_tts_text(for_split)]
        return [chunk for chunk in chunks if c.has_pronounceable_text(chunk)]

    def test_tilde_no_longer_becomes_its_own_chunk(self):
        self.assertEqual(
            self.build("全然知らないんだよね 教えてくれると嬉しいな〜"),
            ["全然知らないんだよね教えてくれると嬉しいな〜"],
        )

    def test_symbol_never_becomes_its_own_chunk(self):
        # 均等分割になったので「〜」は前の文字と一緒のチャンクに入る。
        self.assertEqual(self.build("あ" * 22 + "〜"), ["あ" * 12, "あ" * 10 + "〜"])

    def test_no_single_char_chunk(self):
        self.assertEqual(self.build("あ" * 22 + "ね"), ["あ" * 12, "あ" * 10 + "ね"])

    def test_symbol_only_chunk_is_still_filtered(self):
        # 記号だけのチャンクが何かの経路で残っても合成には回さない (保険)。
        self.assertEqual(self.build("こんにちは。〜。"), ["こんにちは"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
