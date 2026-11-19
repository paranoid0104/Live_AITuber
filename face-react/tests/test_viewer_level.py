"""level_up_suffix() の新規/常連判定テスト (viewer dict の comment_count / first_seen)。

ChatbotPortraitServer や viewer_db (sqlite) は使わず、chatbot_api モジュールの
純関数を直接テストする (tests/test_speech_emotion_override.py の様式に倣う)。
"""

import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chatbot_api as c

THREE_DAYS_SECONDS = 259200


class LevelUpSuffixViewerContextTests(unittest.TestCase):
    def test_new_viewer_gets_welcome_phrasing(self):
        # 今日きたばかり (first_seen=now)・コメント数少 (5) → 「来てくれてありがとう」
        viewer = {"comment_count": 5, "first_seen": time.time()}
        suffix = c.level_up_suffix(1, 2, "なが人", viewer=viewer)
        self.assertIn("来てくれてありがとう", suffix)
        self.assertNotIn("いつもありがとう", suffix)

    def test_veteran_viewer_keeps_legacy_phrasing(self):
        # 30日前から視聴・コメント数多 (200) → 従来の「いつもありがとう」
        viewer = {"comment_count": 200, "first_seen": time.time() - 30 * 86400}
        suffix = c.level_up_suffix(9, 10, "常連さん", viewer=viewer)
        self.assertIn("いつもありがとう", suffix)
        self.assertNotIn("来てくれてありがとう", suffix)

    def test_viewer_none_keeps_legacy_phrasing(self):
        # viewer を特定できない (platform/user_id 無し等) 呼び出し元は従来動作にフォールバック。
        suffix = c.level_up_suffix(1, 2, "視聴者", viewer=None)
        self.assertIn("いつもありがとう", suffix)

    def test_low_comment_count_alone_triggers_welcome_even_if_first_seen_old(self):
        # OR 条件: first_seen が古くてもコメント数が少なければ新規寄り扱い。
        viewer = {"comment_count": 30, "first_seen": time.time() - 30 * 86400}
        suffix = c.level_up_suffix(1, 2, "久々さん", viewer=viewer)
        self.assertIn("来てくれてありがとう", suffix)

    def test_recent_first_seen_alone_triggers_welcome_even_if_comment_count_high(self):
        # OR 条件: コメント数が多くても first_seen が3日未満なら新規寄り扱い
        # (短時間に大量コメントしたケース)。
        viewer = {"comment_count": 200, "first_seen": time.time() - 60}
        suffix = c.level_up_suffix(1, 2, "連投さん", viewer=viewer)
        self.assertIn("来てくれてありがとう", suffix)

    def test_boundary_exactly_three_days_is_not_newcomer(self):
        # first_seen からの経過が「3日未満」の境界 (ちょうど259200秒) は新規扱いしない。
        viewer = {"comment_count": 200, "first_seen": time.time() - THREE_DAYS_SECONDS}
        suffix = c.level_up_suffix(1, 2, "境界さん", viewer=viewer)
        self.assertIn("いつもありがとう", suffix)

    def test_missing_fields_do_not_crash_and_default_to_legacy_phrasing(self):
        # comment_count/first_seen が欠けた viewer dict でも例外を出さない。
        suffix = c.level_up_suffix(1, 2, "データ欠損さん", viewer={})
        self.assertIn("いつもありがとう", suffix)

    def test_new_level_and_name_are_interpolated(self):
        viewer = {"comment_count": 5, "first_seen": time.time()}
        suffix = c.level_up_suffix(4, 5, "テスト太郎", viewer=viewer)
        self.assertIn("テスト太郎さんレベル5になったね", suffix)


if __name__ == "__main__":
    unittest.main()
