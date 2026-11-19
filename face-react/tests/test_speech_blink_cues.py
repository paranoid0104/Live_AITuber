"""SpeechSession.blink_cues の消化ロジック (consume_blink_cues) のテスト。

跨ぎ判定 (cue を跨いだら発火)・古い cue の破棄 (window 超過)・二重発火なし
(index が単調に進む) を検証する。chatbot_api を経由する薄い純関数なので、
tests/test_speech_blink.py と同じやり方で chatbot_api を直接 import する。
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chatbot_api as c


class ConsumeBlinkCuesTests(unittest.TestCase):
    def test_no_cues_returns_index_zero_and_no_fire(self):
        index, fired = c.consume_blink_cues([], 0, speech_t=5.0)
        self.assertEqual(index, 0)
        self.assertEqual(fired, 0)

    def test_speech_t_before_first_cue_does_not_advance(self):
        cues = [0.5, 1.0]
        index, fired = c.consume_blink_cues(cues, 0, speech_t=0.3)
        self.assertEqual(index, 0)
        self.assertEqual(fired, 0)

    def test_crossing_a_cue_advances_index_and_fires(self):
        cues = [0.5, 1.0]
        index, fired = c.consume_blink_cues(cues, 0, speech_t=0.5)
        self.assertEqual(index, 1)
        self.assertEqual(fired, 1)

    def test_old_cues_beyond_window_are_discarded_without_firing(self):
        # 大きくフレームが飛んだ場合 (シーク等)、window を超えて遅れた cue は
        # index だけ進めて捨てる (発火させない)。
        cues = [0.5, 1.0]
        index, fired = c.consume_blink_cues(cues, 0, speech_t=2.0, window=0.25)
        self.assertEqual(index, 2)
        self.assertEqual(fired, 0)

    def test_multiple_cues_within_window_all_counted(self):
        cues = [0.10, 0.15]
        index, fired = c.consume_blink_cues(cues, 0, speech_t=0.20, window=0.25)
        self.assertEqual(index, 2)
        self.assertEqual(fired, 2)

    def test_does_not_refire_already_consumed_cues(self):
        # 同じ index から再度呼んでも、既に消化済みの cue は再カウントしない
        # (frame/pose 両経路が呼んでも二重発火しない、という配線側の前提の根拠)。
        cues = [0.5, 1.0]
        index, fired = c.consume_blink_cues(cues, 0, speech_t=0.5)
        self.assertEqual((index, fired), (1, 1))
        index2, fired2 = c.consume_blink_cues(cues, index, speech_t=0.5)
        self.assertEqual((index2, fired2), (1, 0))

    def test_default_window_matches_module_constant(self):
        cues = [1.0]
        speech_t = 1.0 + c.SPEECH_BLINK_CUE_WINDOW_SECONDS
        index, fired = c.consume_blink_cues(cues, 0, speech_t=speech_t)
        self.assertEqual(index, 1)
        self.assertEqual(fired, 1)

        index2, fired2 = c.consume_blink_cues(
            cues, 0, speech_t=speech_t + 0.01
        )
        self.assertEqual(index2, 1)
        self.assertEqual(fired2, 0)


if __name__ == "__main__":
    unittest.main()
