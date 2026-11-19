"""顔アクション action_LookRight / action_LookLeft と、POST /face/action の予約・即時再生のテスト。

エンベロープ自体は tests/test_face_actions.py、時計の配線は tests/test_speech_pose_blend.py が見る。
ここは (1) 首振りの向きと merge_action の加算、(2) after_speech 予約が次の発話に付くこと、
(3) /face/action の受け付け条件を見る。直接実行: python tests/test_face_actions_look.py
"""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

import chatbot_api as c
from character_config import FaceCharacter

FAKE_CHARACTER = FaceCharacter("ユイ", "ユイ", Path("face.png"), "yui_sbv2", 0, {})
import face_actions as fa

RIGHT = fa.FACE_ACTIONS["action_LookRight"]
LEFT = fa.FACE_ACTIONS["action_LookLeft"]
D = fa.action_duration("action_LookRight")


class LookActionTests(unittest.TestCase):
    def test_peak_sign_at_mid_hold(self):
        self.assertAlmostEqual(fa.action_params("action_LookRight", D / 2)["rotate_yaw"], RIGHT["peak"])
        self.assertAlmostEqual(fa.action_params("action_LookLeft", D / 2)["rotate_yaw"], LEFT["peak"])
        self.assertLess(RIGHT["peak"], 0)
        self.assertGreater(LEFT["peak"], 0)

    def test_outside_duration_is_empty(self):
        for name in ("action_LookRight", "action_LookLeft"):
            self.assertEqual(fa.action_params(name, -0.1), {})
            self.assertEqual(fa.action_params(name, fa.action_duration(name) + 0.01), {})

    def test_merge_adds_yaw_and_overwrites_wink(self):
        params = {"rotate_yaw": 3.0, "wink": 5.0}
        fa.merge_action(params, {"rotate_yaw": -12.0, "wink": 25.0})
        self.assertAlmostEqual(params["rotate_yaw"], -9.0)
        self.assertEqual(params["wink"], 25.0)

    def test_merge_adds_to_missing_key(self):
        self.assertEqual(fa.merge_action({}, {"rotate_yaw": 12.0}), {"rotate_yaw": 12.0})


class PendingActionTests(unittest.TestCase):
    """create_speech_session_from_audio_bytes が after_speech の予約を拾う。"""

    def setUp(self):
        self.now = 100.0
        for obj, name, fn in [
            (c.time, "monotonic", lambda: self.now),
            (c.time, "sleep", lambda s: None),
            (c, "trim_audio_leading_silence", lambda b, s: b),
            (c, "get_audio_duration_ms", lambda p: 1000.0),
            (c, "build_viseme_timeline", lambda **k: []),
            (c, "build_speech_head_motion", lambda p, seed: (None, [])),
            (c, "speech_pose_offset", lambda *a, **k: None),
            (c, "load_idle_motion_settings", lambda: {}),
        ]:
            p = mock.patch.object(obj, name, fn)
            p.start()
            self.addCleanup(p.stop)
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.server = types.SimpleNamespace(
            session_dir=Path(tmp.name), sessions={}, last_action=None,
            current_idle_time=lambda: 0.0, pending_face_action=None,
        )
        self.create = types.MethodType(c.ChatbotPortraitServer.create_speech_session_from_audio_bytes, self.server)

    def test_pending_is_consumed_once(self):
        self.server.pending_face_action = ("action_LookLeft", self.now + 20.0)
        self.assertEqual(self.create("a", b"x").action, "action_LookLeft")
        self.assertIsNone(self.server.pending_face_action)
        self.assertIsNone(self.create("b", b"x").action)

    def test_expired_pending_is_ignored_and_cleared(self):
        self.server.pending_face_action = ("action_LookLeft", self.now - 0.1)
        self.assertIsNone(self.create("a", b"x").action)
        self.assertIsNone(self.server.pending_face_action)

    def test_explicit_action_wins(self):
        self.server.pending_face_action = ("action_LookLeft", self.now + 20.0)
        self.assertEqual(self.create("a", b"x", action="action_wink").action, "action_wink")


class _FakeServer:
    """create_app が作るサーバーの代わり (GPU・モデルを読み込まない)。最後の1つを instances で覚える。"""

    instances: list = []

    def __init__(self, *args, **kwargs):
        self.last_action = None
        self.last_speech_frame_at = 0.0
        self.pending_face_action = None
        _FakeServer.instances.append(self)


class FaceActionEndpointTests(unittest.TestCase):
    def setUp(self):
        _FakeServer.instances.clear()
        self.now = 100.0
        for obj, name, value in [
            (c, "ChatbotPortraitServer", _FakeServer),
            (c.time, "monotonic", lambda: self.now),
        ]:
            p = mock.patch.object(obj, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.client = TestClient(c.create_app(FAKE_CHARACTER))
        self.server = _FakeServer.instances[-1]

    def _post(self, **body):
        return self.client.post("/face/action", json=body)

    def test_unknown_name_is_400(self):
        self.assertEqual(self._post(name="action_nope").status_code, 400)

    def test_now_refused_right_after_speech_frame(self):
        self.server.last_speech_frame_at = self.now - 0.5
        self.assertEqual(self._post(name="action_LookLeft").json(), {"ok": True, "played": False})
        self.assertIsNone(self.server.last_action)
        self.now += 1.0  # 発話フレームが止まって1秒経てば通る
        self.assertEqual(self._post(name="action_LookLeft").json(), {"ok": True, "played": True})

    def test_now_plays_then_busy_until_finished(self):
        self.assertEqual(self._post(name="action_LookLeft").json(), {"ok": True, "played": True})
        self.assertEqual(self.server.last_action[0], "action_LookLeft")
        self.assertEqual(self._post(name="action_LookRight").json(), {"ok": True, "played": False})
        self.now += D + 0.1
        self.assertEqual(self._post(name="action_LookRight").json(), {"ok": True, "played": True})

    def test_after_speech_queues_with_20s_expiry(self):
        res = self._post(name="action_LookLeft", timing="after_speech")
        self.assertEqual(res.json(), {"ok": True, "queued": True})
        self.assertEqual(self.server.pending_face_action, ("action_LookLeft", self.now + 20.0))


if __name__ == "__main__":
    unittest.main()
