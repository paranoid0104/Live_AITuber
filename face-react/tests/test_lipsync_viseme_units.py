import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chatbot_api as c


def unit_summary(text: str):
    return [
        (unit["name"], unit.get("source"), unit.get("closure_ms"))
        for unit in c.extract_viseme_units_from_text(text)
    ]


class LipsyncVisemeUnitTests(unittest.TestCase):
    def test_bilabial_m_closure_uses_45ms(self):
        units = unit_summary("\u3059\u307f\u307e\u305b\u3093")

        self.assertEqual(
            units,
            [
                ("\u3046", "vowel", None),
                ("\u3093", "bilabial_m", 45.0),
                ("\u3044", "vowel", None),
                ("\u3093", "bilabial_m", 45.0),
                ("\u3042", "vowel", None),
                ("\u3048", "vowel", None),
                ("\u3093", "nasal_open", None),  # word-final N -> half-open toward a
            ],
        )

    def test_bilabial_p_b_closure_uses_40ms(self):
        units = unit_summary("\u305f\u3079\u308b")

        self.assertEqual(
            units,
            [
                ("\u3042", "vowel", None),
                ("\u3093", "bilabial_pb", 40.0),
                ("\u3048", "vowel", None),
                ("\u3046", "vowel", None),
            ],
        )

    def test_sokuon_before_bilabial_uses_50ms(self):
        units = unit_summary("\u3044\u3063\u3071\u3044")

        self.assertEqual(
            units,
            [
                ("\u3044", "vowel", None),
                ("\u3093", "sokuon_bilabial", 50.0),
                ("\u3042", "vowel", None),
                ("\u3044", "vowel", None),
            ],
        )

    def test_literal_n_stays_normal_length(self):
        units = unit_summary("\u3055\u3093")

        self.assertEqual(
            units,
            [
                ("\u3042", "vowel", None),
                ("\u3093", "nasal_open", None),  # word-final N -> half-open toward a
            ],
        )

    def test_short_bilabial_closure_survives_frame_sampling(self):
        timeline = c.build_viseme_timeline("\u305f\u3079\u308b", duration_ms=1200, fps=20)

        self.assertTrue(any(item["viseme"].startswith("\u3093") for item in timeline))

    def test_bilabial_closure_does_not_create_large_parameter_jump(self):
        timeline = c.build_viseme_timeline("\u305f\u3079\u308b", duration_ms=1200, fps=20)
        keys = ("aaa", "eee", "woo")
        max_jump = 0.0
        for left, right in zip(timeline, timeline[1:]):
            max_jump = max(
                max_jump,
                max(abs(right["params"][key] - left["params"][key]) for key in keys),
            )

        self.assertLessEqual(max_jump, 45.0)


class SpeechTailNoClosingNTests(unittest.TestCase):
    """発話 (close_tail=False) では文末に ん を挿入しない (2026-08-25 運用判断)。

    既存呼び出し (close_tail 省略=True) は従来通り末尾に ん を足す。
    """

    def test_default_close_tail_still_appends_n(self):
        timeline = c.build_viseme_timeline("たべる", duration_ms=1200, fps=20)
        self.assertEqual(timeline[-1]["viseme"], "ん")
        self.assertEqual(timeline[-1]["end_ms"], 1200.0)

    def test_close_tail_false_holds_last_viseme_through_tail(self):
        timeline = c.build_viseme_timeline("たべる。", duration_ms=1200, fps=20, close_tail=False)
        self.assertEqual(timeline[-1]["end_ms"], 1200.0)
        # 最後は「る」の母音 (う) を保持し、ん で口を閉じない。
        self.assertEqual(timeline[-1]["viseme"], "う")

    def test_close_tail_false_strips_trailing_punctuation_n_in_reading_path(self):
        # 読み仮名パス (reading 指定) では文末の句読点が ん ユニットになるので、除去される。
        timeline = c.build_viseme_timeline(
            "たべる。", duration_ms=1200, fps=20, reading="タベル。", close_tail=False
        )
        self.assertEqual(timeline[-1]["viseme"], "う")

    def test_close_tail_false_keeps_word_final_real_nasal(self):
        # 単語として実際に ん で終わる発話は、挿入ではないので保持される。
        timeline = c.build_viseme_timeline("うん", duration_ms=800, fps=20, close_tail=False)
        self.assertEqual(timeline[-1]["viseme"], "ん")

    def test_close_tail_false_keeps_mid_sentence_pause_n(self):
        # 文中の読点由来ポーズ (pau) の ん は残る。除去は文末のみ。
        timeline = c.build_viseme_timeline("うん、そう。", duration_ms=1500, fps=20, close_tail=False)
        self.assertTrue(any(item["viseme"].startswith("ん") for item in timeline[:-1]))
        self.assertEqual(timeline[-1]["viseme"], "お")

    def test_close_tail_false_punctuation_only_text_falls_back_to_n(self):
        # 句読点だけの発話は除去すると空になるので、従来のフォールバック (ん) を維持。
        timeline = c.build_viseme_timeline("。", duration_ms=400, fps=20, close_tail=False)
        self.assertEqual(timeline[-1]["viseme"], "ん")


if __name__ == "__main__":
    unittest.main()
