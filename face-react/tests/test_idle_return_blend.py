"""発話が終わって idle モーションに戻る瞬間の顔ポーズのスナップを解消する
「idle 復帰ブレンド」(blend_idle_from_speech / IDLE_RETURN_BLEND_SECONDS) のテスト。

背景: 発話中のポーズは speech_pose_params() が live idle ポーズ→規定ポーズ (ready) へ
SPEECH_POSE_BLEND_SECONDS でブレンドする (9d96207f、tests/test_speech_pose_blend.py 参照)。
これは「開始側」の対称。しかし発話が終わって idle_normal_params() に戻る瞬間は
何もブレンドしておらず、最後の発話ポーズ (ready 基準 + リップシンク揺れ + gaze) から
今の idle ポーズへ瞬間移動 (スナップ) していた。本ファイルは「終了側」--
最後に描いた発話ポーズ (last_speech_pose) から idle ポーズへ IDLE_RETURN_BLEND_SECONDS
かけて滑らかに戻す blend_idle_from_speech() / _remember_speech_pose() をテストする。

tests/test_speech_pose_blend.py と同じ流儀 (unittest, types.MethodType で本物の
メソッドを軽量スタブに束縛し、LivePortrait 推論本体だけスタブ化) を踏襲する。
時刻は time.monotonic() を使うので、sleep せず time.monotonic をパッチして
last_speech_pose_at からの経過秒数を直接制御する。
"""

import asyncio
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import chatbot_api as c
import face_actions as fa


class IdleEmotionOverride:
    """test_speech_blink.py / test_speech_pose_blend.py と同じ:
    IDLE_EMOTION_OVERRIDE を一時的に差し替えるヘルパー。"""

    def __init__(self, mode: str):
        self.mode = mode
        self.previous = c.IDLE_EMOTION_OVERRIDE

    def __enter__(self):
        c.IDLE_EMOTION_OVERRIDE = self.mode

    def __exit__(self, exc_type, exc, tb):
        c.IDLE_EMOTION_OVERRIDE = self.previous


def idle_pose(**overrides) -> dict:
    """テスト用の「今の idle ポーズ」。idle_normal_params() が返す全キー
    (_BASE_POSE_KEYS) を含む dict にする。"""
    pose = {key: 0.0 for key in c._BASE_POSE_KEYS}
    pose.update(overrides)
    return pose


class _PoseMemoryStub:
    """_remember_speech_pose / blend_idle_from_speech だけを試すための軽量スタブ。

    ChatbotPortraitServer.__init__ (LivePortrait 等の重い依存) を一切経由せず、
    本物のメソッドを types.MethodType で束縛して使う
    (test_speech_pose_blend.py の _FakeRenderServer と同じ流儀)。
    """

    def __init__(self):
        self.last_speech_pose: dict | None = None
        self.last_speech_pose_at: float = 0.0
        self._remember_speech_pose = types.MethodType(c.ChatbotPortraitServer._remember_speech_pose, self)
        self.blend_idle_from_speech = types.MethodType(c.ChatbotPortraitServer.blend_idle_from_speech, self)


class RememberSpeechPoseTests(unittest.TestCase):
    """_remember_speech_pose() 単体 (項目8)。"""

    def test_only_pose_keys_are_stored_not_mouth_params(self):
        # 発話中の params には aaa/eee/woo などの口パクパラメータや wink/src_ratio も
        # 混ざっているが、last_speech_pose には姿勢キー (_BASE_POSE_KEYS) だけを残す。
        # 口の開きまで idle 復帰ブレンドに混ぜると、発話終了直後の idle で最後の
        # 音素の口の形が一瞬残ってしまう。
        stub = _PoseMemoryStub()
        params = idle_pose(rotate_pitch=1.5, rotate_yaw=-2.0, blink=-3.0, smile=0.5)
        params.update({"aaa": -13.0, "eee": 0.0, "woo": 14.0, "wink": 0.0, "src_ratio": 1.0})

        stub._remember_speech_pose(params)

        self.assertEqual(set(stub.last_speech_pose.keys()), set(c._BASE_POSE_KEYS))
        self.assertNotIn("aaa", stub.last_speech_pose)
        self.assertNotIn("eee", stub.last_speech_pose)
        self.assertNotIn("woo", stub.last_speech_pose)
        self.assertNotIn("wink", stub.last_speech_pose)
        self.assertAlmostEqual(stub.last_speech_pose["rotate_pitch"], 1.5)
        self.assertAlmostEqual(stub.last_speech_pose["blink"], -3.0)


class BlendIdleFromSpeechTests(unittest.TestCase):
    """blend_idle_from_speech() 単体 (項目1, 2, 3, 4, 5, 7)。

    time.monotonic() をパッチし、last_speech_pose_at を直接書き換えることで
    sleep なしに経過時間を作る (指示通り)。
    """

    def setUp(self):
        self.stub = _PoseMemoryStub()
        self.blend_sec = 0.35
        self.fake_now = 1_000.0
        patcher = mock.patch.object(c.time, "monotonic", side_effect=lambda: self.fake_now)
        self.addCleanup(patcher.stop)
        patcher.start()

    def _snapshot(self, **overrides) -> dict:
        params = idle_pose(**overrides)
        self.stub._remember_speech_pose(params)
        return params

    def test_immediately_after_speech_matches_last_speech_pose(self):
        # 項目1: スナップショット直後 (elapsed=0) の idle ポーズは
        # 「最後の発話ポーズ」と完全に一致する (fake_now を進めていないので
        # elapsed はちょうど 0、丸め誤差なしで厳密一致する)。
        last = self._snapshot(rotate_pitch=5.0, rotate_yaw=-3.0, rotate_roll=1.0, blink=-2.0, smile=0.4)
        target = idle_pose(rotate_pitch=-1.15, rotate_yaw=0.0, rotate_roll=0.0, blink=0.0, smile=0.0)

        blended = self.stub.blend_idle_from_speech(target, self.blend_sec)

        for key in c._BASE_POSE_KEYS:
            self.assertAlmostEqual(blended[key], last[key], places=6, msg=key)

    def test_elapsed_at_blend_sec_matches_normal_idle_pose(self):
        # 項目2: 経過が blend_sec に到達 (以上) すると、通常の idle ポーズ
        # (旧挙動、=target そのまま) に一致する。浮動小数の境界丸め方向に依存しない
        # よう、境界のわずかに先 (1e-6 マージン) を経過させる。
        self._snapshot(rotate_pitch=5.0, rotate_yaw=-3.0, blink=-2.0)
        self.stub.last_speech_pose_at = self.fake_now - self.blend_sec - 1e-6
        target = idle_pose(rotate_pitch=-1.15, rotate_yaw=1.2, blink=-0.5)

        blended = self.stub.blend_idle_from_speech(target, self.blend_sec)

        self.assertEqual(blended, target)

    def test_midpoint_is_between_snapshot_and_idle_pose(self):
        # 項目3: 中間 (elapsed = blend_sec/2) は両者の間にある。
        last = self._snapshot(rotate_pitch=6.0, blink=-4.0, smile=0.6)
        self.stub.last_speech_pose_at = self.fake_now - (self.blend_sec * 0.5)
        target = idle_pose(rotate_pitch=-1.15, blink=0.0, smile=0.0)

        blended = self.stub.blend_idle_from_speech(target, self.blend_sec)

        lo_pitch, hi_pitch = sorted((last["rotate_pitch"], target["rotate_pitch"]))
        self.assertTrue(lo_pitch < blended["rotate_pitch"] < hi_pitch)
        lo_blink, hi_blink = sorted((last["blink"], target["blink"]))
        self.assertTrue(lo_blink < blended["blink"] < hi_blink)
        lo_smile, hi_smile = sorted((last["smile"], target["smile"]))
        self.assertTrue(lo_smile < blended["smile"] < hi_smile)

    def test_no_snapshot_passes_params_through_unchanged(self):
        # 項目4: 直前に発話していなければ (last_speech_pose is None)、params は
        # 完全に素通しする (通常の idle は完全に現状維持)。
        target = idle_pose(rotate_pitch=-1.15, rotate_yaw=2.0)

        blended = self.stub.blend_idle_from_speech(target, self.blend_sec)

        self.assertEqual(blended, target)

    def test_blend_sec_zero_snaps_immediately(self):
        # 項目5: blend_sec=0 は旧挙動 (即座に idle へスナップ) と等価。
        self._snapshot(rotate_pitch=5.0)
        target = idle_pose(rotate_pitch=-1.15)

        blended = self.stub.blend_idle_from_speech(target, 0.0)

        self.assertEqual(blended, target)

    def test_last_speech_pose_cleared_after_blend_completes(self):
        # 項目7: ブレンド完了 (経過 >= blend_sec) 後は last_speech_pose が
        # None に落ち、以後の呼び出しの判定コストが消える。
        self._snapshot(rotate_pitch=5.0)
        self.assertIsNotNone(self.stub.last_speech_pose)
        self.stub.last_speech_pose_at = self.fake_now - self.blend_sec - 1e-6

        self.stub.blend_idle_from_speech(idle_pose(), self.blend_sec)

        self.assertIsNone(self.stub.last_speech_pose)

    def test_last_speech_pose_kept_while_still_within_window(self):
        # ブレンド完了前 (経過 < blend_sec) は last_speech_pose を消さない。
        self._snapshot(rotate_pitch=5.0)
        self.stub.last_speech_pose_at = self.fake_now - (self.blend_sec * 0.5)

        self.stub.blend_idle_from_speech(idle_pose(), self.blend_sec)

        self.assertIsNotNone(self.stub.last_speech_pose)


class _FakeIdleRenderServer:
    """render_idle_normal_frame の「ポーズ計算」部分を本物のメソッドのまま動かすための
    軽量な代役 (tests/test_speech_pose_blend.py の _FakeRenderServer と同じ流儀)。

    LivePortrait 推論本体 (render_array) だけをスタブに差し替え、tick_idle_engine /
    blend_idle_from_speech / render_encoded / render_idle_normal_frame は
    ChatbotPortraitServer の実メソッドを types.MethodType で束縛して使う。
    face_idle_engine=None にすることで tick_idle_engine() は決定論的な
    ZERO_ENGINE_MOTION を返す短絡パスを通る。
    """

    def __init__(self):
        self.face_idle_engine = None
        self.matting = None
        self.matting_worker = None
        self.hybrid_alpha_enabled = False
        self.image_restoration_mode = "off"
        self.last_speech_pose: dict | None = None
        self.last_speech_pose_at: float = 0.0
        self.captured_requests: list = []

        def _fake_render_array(request, use_lip_avatar=False, **kwargs):
            self.captured_requests.append(request)
            return np.zeros((8, 8, 3), dtype=np.uint8)

        self.render_array = _fake_render_array
        self.tick_idle_engine = types.MethodType(c.ChatbotPortraitServer.tick_idle_engine, self)
        self.matting_active = types.MethodType(c.ChatbotPortraitServer.matting_active, self)
        self.encode_image = c.ChatbotPortraitServer.encode_image
        self.render_encoded = types.MethodType(c.ChatbotPortraitServer.render_encoded, self)
        self.blend_idle_from_speech = types.MethodType(c.ChatbotPortraitServer.blend_idle_from_speech, self)
        self.render_idle_normal_frame = types.MethodType(c.ChatbotPortraitServer.render_idle_normal_frame, self)


class IdleReturnBlendThreePathParityTests(unittest.TestCase):
    """render_idle_normal_frame / GET /idle/normal/params / GET /idle/normal/pose.json の
    3経路 (項目6) が同じ idle_return_blend_sec で同じブレンド結果を返すこと。

    後者2つは create_app() 内のクロージャなので直接呼び出せない。そのため
    chatbot_api.py の該当ハンドラ本体と一字一句同じ呼び出し列
    (server.tick_idle_engine() -> apply_pointer_gaze(idle_normal_params(...)) ->
    server.blend_idle_from_speech(...)) をここで再現し、render_idle_normal_frame
    (本物のメソッド) が実際に描画したポーズと突き合わせる。
    """

    def setUp(self):
        self.server = _FakeIdleRenderServer()
        self.fake_now = 2_000.0
        patcher = mock.patch.object(c.time, "monotonic", side_effect=lambda: self.fake_now)
        self.addCleanup(patcher.stop)
        patcher.start()

    def _seed_last_speech_pose(self) -> None:
        # 3経路それぞれの直前で同じスナップショットを再セットし、どの経路を先に
        # 呼んでも (blend_idle_from_speech が消費/更新して) 他の経路の入力が
        # ズレないようにする。
        self.server.last_speech_pose = {
            "rotate_pitch": 6.0,
            "rotate_yaw": -4.0,
            "rotate_roll": 1.0,
            "eyebrow": -10.0,
            "blink": -2.0,
            "pupil_x": 0.3,
            "pupil_y": -0.2,
            "smile": 0.4,
        }
        self.server.last_speech_pose_at = self.fake_now - (c.IDLE_RETURN_BLEND_SECONDS * 0.5)

    def _params_endpoint_equivalent(self, t, gaze_x=0.0, gaze_y=0.0, gaze_roll=None) -> dict:
        # GET /idle/normal/params ハンドラ本体と同じ呼び出し列。
        motion = self.server.tick_idle_engine()
        params = c.apply_pointer_gaze(
            c.idle_normal_params(t, motion=motion),
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            gaze_roll=gaze_roll,
            replace_head_pose=True,
        )
        idle_return_blend_sec = float(
            c.load_idle_motion_settings().get("idle_return_blend_sec", c.IDLE_RETURN_BLEND_SECONDS)
        )
        return self.server.blend_idle_from_speech(params, idle_return_blend_sec)

    def _pose_json_endpoint_equivalent(self, t, gaze_x=0.0, gaze_y=0.0, gaze_roll=None) -> dict:
        # GET /idle/normal/pose.json ハンドラ本体と同じ呼び出し列。
        motion = self.server.tick_idle_engine()
        params = c.apply_pointer_gaze(
            c.idle_normal_params(t, motion=motion),
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            gaze_roll=gaze_roll,
            replace_head_pose=True,
        )
        idle_return_blend_sec = float(
            c.load_idle_motion_settings().get("idle_return_blend_sec", c.IDLE_RETURN_BLEND_SECONDS)
        )
        params = self.server.blend_idle_from_speech(params, idle_return_blend_sec)
        return {
            "pitch": float(params.get("rotate_pitch", 0.0)),
            "yaw": float(params.get("rotate_yaw", 0.0)),
            "roll": float(params.get("rotate_roll", 0.0)),
        }

    def test_three_paths_agree_mid_blend(self):
        with IdleEmotionOverride("idle_fear"):
            self._seed_last_speech_pose()
            self.server.render_idle_normal_frame(0.3, "JPEG")
            request = self.server.captured_requests[-1]

            self._seed_last_speech_pose()
            params_result = self._params_endpoint_equivalent(0.3)

            self._seed_last_speech_pose()
            pose_result = self._pose_json_endpoint_equivalent(0.3)

        self.assertAlmostEqual(request.rotate_pitch, params_result["rotate_pitch"], places=6)
        self.assertAlmostEqual(request.rotate_yaw, params_result["rotate_yaw"], places=6)
        self.assertAlmostEqual(request.rotate_roll, params_result["rotate_roll"], places=6)

        self.assertAlmostEqual(request.rotate_pitch, pose_result["pitch"], places=6)
        self.assertAlmostEqual(request.rotate_yaw, pose_result["yaw"], places=6)
        self.assertAlmostEqual(request.rotate_roll, pose_result["roll"], places=6)

    def test_three_paths_agree_after_blend_completes(self):
        # ブレンド完了後 (経過 >= blend_sec) も3経路が一致する
        # (= 通常の idle ポーズにすべて収束していること)。
        idle_return_blend_sec = float(
            c.load_idle_motion_settings().get("idle_return_blend_sec", c.IDLE_RETURN_BLEND_SECONDS)
        )
        with IdleEmotionOverride("idle_fear"):
            self.server.last_speech_pose = {"rotate_pitch": 6.0, "rotate_yaw": -4.0, "rotate_roll": 1.0}
            self.server.last_speech_pose_at = self.fake_now - idle_return_blend_sec - 1e-6
            self.server.render_idle_normal_frame(0.3, "JPEG")
            request = self.server.captured_requests[-1]

            self.server.last_speech_pose = {"rotate_pitch": 6.0, "rotate_yaw": -4.0, "rotate_roll": 1.0}
            self.server.last_speech_pose_at = self.fake_now - idle_return_blend_sec - 1e-6
            pose_result = self._pose_json_endpoint_equivalent(0.3)

        self.assertAlmostEqual(request.rotate_pitch, pose_result["pitch"], places=6)
        self.assertAlmostEqual(request.rotate_yaw, pose_result["yaw"], places=6)
        self.assertAlmostEqual(request.rotate_roll, pose_result["roll"], places=6)


class IdleActionTests(unittest.TestCase):
    """発話終了後の action (ウインク) が idle フレームに乗り、その間だけ瞬目を抑制すること。"""

    D = fa.action_duration("action_wink")  # 全体の長さ (duration + hold)

    def setUp(self):
        self.server = _FakeIdleRenderServer()
        self.now = 100.0
        patcher = mock.patch.object(c.time, "monotonic", lambda: self.now)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_idle_frame_carries_wink_while_action_plays(self):
        self.server.last_action = ("action_wink", self.D / 2, self.now)
        self.server.render_idle_normal_frame(0.3, "JPEG")
        self.assertGreater(self.server.captured_requests[-1].wink, 24.0)

    def test_idle_frame_has_no_wink_without_action(self):
        self.server.render_idle_normal_frame(0.3, "JPEG")
        self.assertEqual(self.server.captured_requests[-1].wink, 0.0)

    def test_blink_is_suppressed_only_while_action_plays(self):
        class _BlinkingEngine:
            """常に満瞬目 (-20) を出す FaceIdleEngine の代役。"""

            def set_emotion(self, emotion):
                pass

            def tick(self, dt):
                return {**c.ZERO_ENGINE_MOTION, "blink": -20.0}

        self.server.face_idle_engine = _BlinkingEngine()
        self.server.last_speech_tick_at = 0.0
        self.server.idle_engine_last_time = 0.0

        self.assertAlmostEqual(self.server.tick_idle_engine()["blink"], -20.0)
        self.server.last_action = ("action_wink", self.D / 2, self.now)
        self.assertEqual(self.server.tick_idle_engine()["blink"], 0.0)



class DeferredFrameTests(unittest.TestCase):
    """顔フレームの経路は defer=True で起動だけ同期に行い、GPU 待ちとエンコードをスレッドに出す
    (finish_deferred_frame)。仕上げたバイト列が同期版と同じで、マスク (packed) も落ちないこと。"""

    def test_deferred_bytes_match_sync(self):
        server = _FakeIdleRenderServer()
        sync_bytes = server.render_idle_normal_frame(0.3, "JPEG")[0]
        deferred_bytes, render_ms, encode_ms = asyncio.run(
            server.render_idle_normal_frame(0.3, "JPEG", defer=True)
        )
        self.assertEqual(deferred_bytes, sync_bytes)
        self.assertGreaterEqual(render_ms, 0.0)
        self.assertGreaterEqual(encode_ms, 0.0)

    def test_deferred_packs_mask(self):
        import io
        from PIL import Image
        server = _FakeIdleRenderServer()
        server.matting_active = lambda: True
        server._compute_mask = lambda image: np.full(image.shape[:2], 255, dtype=np.uint8)
        jpg = asyncio.run(server.render_idle_normal_frame(0.3, "JPEG", pack_mask=True, defer=True))[0]
        # RGB (8) + マスク (幅 256) の packed になる。
        self.assertEqual(Image.open(io.BytesIO(jpg)).size, (8 + 256, 8))

if __name__ == "__main__":
    unittest.main()
