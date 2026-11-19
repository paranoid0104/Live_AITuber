"""発話開始時の「規定位置への瞬間移動 (スナップ)」を解消する live→ready ポーズ
ブレンド (speech_pose_params の blend_sec) のテスト。

背景: speech_ready_base_pose() は静的な (motion 抜きの) 基準ポーズなので、発話開始の
瞬間にそこへ params.update() されると、idle エンジンが動かしていた「今の顔」から
規定位置へ瞬間移動して見えた。speech_pose_params() に blend_sec を導入し、t=0 では
live idle ポーズ (motion 込み) と一致させ、そこから blend_sec 秒かけて ready へ
滑らかに遷移させることでこれを解消する。

tests/test_speech_blink.py と同じ流儀 (sys.path 挿入 / IdleEmotionOverride /
make_motion) を踏襲する。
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
    """test_speech_blink.py と同じ: IDLE_EMOTION_OVERRIDE を一時的に差し替えるヘルパー。"""

    def __init__(self, mode: str):
        self.mode = mode
        self.previous = c.IDLE_EMOTION_OVERRIDE

    def __enter__(self):
        c.IDLE_EMOTION_OVERRIDE = self.mode

    def __exit__(self, exc_type, exc, tb):
        c.IDLE_EMOTION_OVERRIDE = self.previous


def make_motion(**overrides) -> dict:
    motion = dict(c.ZERO_ENGINE_MOTION)
    motion.update(overrides)
    return motion


class SpeechPoseBlendParamsTests(unittest.TestCase):
    """speech_pose_params() 単体のブレンド挙動 (項目1-5, 7)。"""

    def test_t_zero_matches_live_idle_pose_no_snap(self):
        # 発話開始の瞬間 (t=0) は「今の顔」(idle エンジン込みの live ポーズ) と
        # 一致するべき。旧実装はここで静的な ready ポーズへ瞬間移動していた。
        motion = make_motion(rotate_pitch=1.2, rotate_yaw=-0.8, rotate_roll=0.3)
        with IdleEmotionOverride("idle_fear"):
            live = c.idle_normal_params(0.5, motion=motion)
            pose = c.speech_pose_params(t=0.0, base_t=0.5, motion=motion)

        self.assertAlmostEqual(pose["rotate_pitch"], live["rotate_pitch"], places=4)
        self.assertAlmostEqual(pose["rotate_yaw"], live["rotate_yaw"], places=4)
        self.assertAlmostEqual(pose["rotate_roll"], live["rotate_roll"], places=4)

    def test_blend_seconds_reached_matches_legacy_ready_pose(self):
        # blend_sec 経過後 (blend=1) は、ready 基準 + 頭部モーションという
        # 従来の speech_pose_params と完全に一致する (=今回の変更が収束後の
        # 互換性を壊していないことの確認)。
        # roll が非ゼロ (head_motion、音声 RMS エンベロープ駆動の頷き) になったため、
        # ready と motion_delta の合成はクォータニオン合成のオイラー分解で行う
        # (単純加算だと交差項の分だけずれる) 。speech_pose_params 本体と同じ
        # apply_quat_to_params/quat_multiply/params_to_quat を使って期待値を再現する。
        motion = make_motion(rotate_pitch=4.0, rotate_yaw=-2.0, blink=-1.0)
        head_motion = {"rotate_pitch": 1.5, "rotate_yaw": -0.9, "rotate_roll": 0.3}
        t = c.SPEECH_POSE_BLEND_SECONDS
        with IdleEmotionOverride("idle_disgust"):
            pose = c.speech_pose_params(t=t, base_t=0.0, motion=motion, head_motion=head_motion)
            ready = c.speech_ready_base_pose(base_t=0.0)

        motion_alpha = c.smoothstep(t / 0.2)
        motion_delta = {
            "rotate_pitch": head_motion["rotate_pitch"] * motion_alpha,
            "rotate_yaw": head_motion["rotate_yaw"] * motion_alpha,
            "rotate_roll": head_motion["rotate_roll"] * motion_alpha,
        }
        expected = c.apply_quat_to_params(
            {}, c.quat_multiply(c.params_to_quat(ready), c.params_to_quat(motion_delta))
        )
        self.assertAlmostEqual(pose["rotate_pitch"], expected["rotate_pitch"], places=3)
        self.assertAlmostEqual(pose["rotate_yaw"], expected["rotate_yaw"], places=3)
        # pupil は常に ready 基準 + エンジンのライブ注視量 (ブレンドの影響を受けない)。
        self.assertAlmostEqual(pose["pupil_x"], ready["pupil_x"], places=4)
        # blink はエンジン値 (-1.0) と ready 基準 (disgust=-1.5) の min。
        self.assertAlmostEqual(pose["blink"], min(ready["blink"], -1.0), places=4)

    def test_midpoint_is_between_live_and_ready_and_converges_monotonically(self):
        motion = make_motion(rotate_pitch=6.0)
        with IdleEmotionOverride("idle_normal"):
            live = c.idle_normal_params(0.0, motion=motion)
            ready = c.speech_ready_base_pose(base_t=0.0)
            early = c.speech_pose_params(t=c.SPEECH_POSE_BLEND_SECONDS * 0.1, base_t=0.0, motion=motion)
            mid = c.speech_pose_params(t=c.SPEECH_POSE_BLEND_SECONDS * 0.5, base_t=0.0, motion=motion)
            late = c.speech_pose_params(t=c.SPEECH_POSE_BLEND_SECONDS * 0.9, base_t=0.0, motion=motion)

        lo, hi = sorted((live["rotate_pitch"], ready["rotate_pitch"]))
        self.assertTrue(lo <= mid["rotate_pitch"] <= hi)
        # t が進むほど ready に近づく (live からの距離が単調に開いていく = ready への
        # 距離が単調に縮む)。
        self.assertLess(
            abs(mid["rotate_pitch"] - ready["rotate_pitch"]),
            abs(early["rotate_pitch"] - ready["rotate_pitch"]),
        )
        self.assertLess(
            abs(late["rotate_pitch"] - ready["rotate_pitch"]),
            abs(mid["rotate_pitch"] - ready["rotate_pitch"]),
        )

    def test_motion_none_falls_back_to_zero_engine_motion_without_exception(self):
        pose = c.speech_pose_params(t=0.1, base_t=0.0, motion=None)
        self.assertIsInstance(pose, dict)
        self.assertIn("rotate_pitch", pose)

    def test_blend_sec_zero_is_immediate_ready_legacy_behavior(self):
        # blend_sec=0 は旧挙動 (即座に ready へスナップ) と等価。
        motion = make_motion(rotate_pitch=5.0, rotate_yaw=-3.0)
        with IdleEmotionOverride("idle_joy"):
            pose = c.speech_pose_params(t=0.0, base_t=0.0, motion=motion, blend_sec=0.0)
            ready = c.speech_ready_base_pose(base_t=0.0)

        self.assertAlmostEqual(pose["rotate_pitch"], ready["rotate_pitch"], places=4)
        self.assertAlmostEqual(pose["rotate_yaw"], ready["rotate_yaw"], places=4)

    def test_non_rotation_keys_match_live_at_t_zero_no_jump(self):
        # blink (および blink から派生する eyebrow) も t=0 で live 側と一致し、跳ねない。
        motion = make_motion(blink=-6.0)
        with IdleEmotionOverride("idle_sadness"):
            live = c.idle_normal_params(0.0, motion=motion)
            pose = c.speech_pose_params(t=0.0, base_t=0.0, motion=motion)

        self.assertAlmostEqual(pose["blink"], live["blink"], places=4)
        self.assertAlmostEqual(
            pose["eyebrow"], c.speech_eyebrow_from_blink(live["blink"]), places=4
        )

    def test_pupil_gaze_delta_is_not_double_counted_across_blend_window(self):
        # pupil_x/pupil_y (L3 注視) は live↔ready ブレンドの対象外にしてあるので、
        # blend の進み具合 (t) に関わらず「ready 基準 + エンジンのライブ注視量」が
        # 常に一定で得られる (=既存の test_speech_blink.py の
        # test_speech_pose_pupil_adds_engine_gaze_delta_on_top_of_base が
        # 前提にしている式のまま)。ここが live 側の値も混ぜてしまうと、
        # blend<1 の間だけ視線が余分にずれる二重加算バグになる。
        motion = make_motion(pupil_x=0.2, pupil_y=-0.1)
        with IdleEmotionOverride("idle_disgust"):
            ready = c.speech_ready_base_pose(base_t=0.0)
            pose_early = c.speech_pose_params(t=0.0, base_t=0.0, motion=motion)
            pose_mid = c.speech_pose_params(t=c.SPEECH_POSE_BLEND_SECONDS * 0.5, base_t=0.0, motion=motion)
            pose_late = c.speech_pose_params(t=c.SPEECH_POSE_BLEND_SECONDS * 2.0, base_t=0.0, motion=motion)

        expected_pupil_x = ready["pupil_x"] + 0.2
        expected_pupil_y = ready["pupil_y"] - 0.1
        for pose in (pose_early, pose_mid, pose_late):
            self.assertAlmostEqual(pose["pupil_x"], expected_pupil_x, places=4)
            self.assertAlmostEqual(pose["pupil_y"], expected_pupil_y, places=4)


class SpeechPreparePoseParamsMotionTests(unittest.TestCase):
    """speech_prepare_pose_params() の motion 引数 (項目3)。"""

    def test_motion_defaults_to_none_keeps_static_start_pose(self):
        # motion 省略時は従来通り (start が静的ポーズのみ) で、
        # tests/test_speech_blink.py の既存アサーションを壊さない。
        with IdleEmotionOverride("idle_fear"):
            prepare = c.speech_prepare_pose_params(t=0.0, base_t=0.8)

        self.assertEqual(prepare["blink"], -4.0)

    def test_explicit_motion_shifts_start_pose_without_exception(self):
        motion = make_motion(rotate_pitch=3.0)
        with IdleEmotionOverride("idle_fear"):
            prepare_no_motion = c.speech_prepare_pose_params(t=0.0, base_t=0.0)
            prepare_with_motion = c.speech_prepare_pose_params(t=0.0, base_t=0.0, motion=motion)

        self.assertIsInstance(prepare_with_motion, dict)
        # SPEECH_READY_PREPARE_SECONDS が 0 になったため alpha は常に 1.0 (=ready) になり、
        # start に motion を混ぜても t=0 の結果自体は変わらない (alpha=1 で start は捨てられる)。
        self.assertAlmostEqual(
            prepare_with_motion["rotate_pitch"], prepare_no_motion["rotate_pitch"], places=4
        )


class SpeechReadyPrepareSecondsRegressionTests(unittest.TestCase):
    """定数変更 (0.28 -> 0.0) の直接的な確認。"""

    def test_prepare_seconds_constant_is_zero(self):
        self.assertEqual(c.SPEECH_READY_PREPARE_SECONDS, 0.0)

    def test_default_speech_session_has_zero_pose_prepare_ms(self):
        session = c.SpeechSession(
            session_id="s",
            text="",
            audio_path="dummy.wav",
            reading=None,
            duration_ms=1000.0,
            timeline=c.build_audio_only_timeline(duration_ms=1000.0),
            fps=30.0,
        )
        self.assertEqual(session.pose_prepare_ms, 0.0)


def make_session(
    session_id: str,
    duration_ms: float = 2000.0,
    base_t: float = 0.4,
    idle_emotion_mode: str | None = "idle_fear",
    pose_prepare_ms: float = 0.0,
):
    timeline = c.build_audio_only_timeline(duration_ms=duration_ms)
    return c.SpeechSession(
        session_id=session_id,
        text="",
        audio_path="dummy.wav",
        reading=None,
        duration_ms=duration_ms,
        timeline=timeline,
        fps=30.0,
        base_t=base_t,
        idle_emotion_mode=idle_emotion_mode,
        pose_prepare_ms=pose_prepare_ms,
    )


class _FakeRenderServer:
    """ChatbotPortraitServer の LivePortrait/BiRefNet 依存 (重いモデルロード) を避けた
    軽量な代役。render_session_frame / session_frame_pose の「ポーズ計算」部分を
    本物のメソッドのまま動かしたいので、重い推論を呼ぶ render_array だけ差し替え、
    他 (tick_idle_engine / fire_speech_blink_cues / apply_speech_motion_blur / encode_image /
    matting_active / render_session_frame / session_frame_pose) は ChatbotPortraitServer の
    実メソッドを types.MethodType で束縛して使う。

    face_idle_engine=None にすることで tick_idle_engine() は
    `if self.face_idle_engine is None: return dict(ZERO_ENGINE_MOTION)` の
    短絡パスを通り、決定論的な motion が得られる (settings ファイルの内容にも
    依存しない)。

    last_speech_pose / last_speech_pose_at / _remember_speech_pose は
    idle 復帰ブレンド (blend_idle_from_speech, tests/test_idle_return_blend.py) の
    起点を render_session_frame / session_frame_pose が毎フレーム更新するために
    必要 (2026-07-26 追加)。ここでは終了側のブレンド自体はテストしないので、
    実メソッドをそのまま束縛して例外なく動けば十分。
    """

    def __init__(self):
        self.sessions: dict[str, c.SpeechSession] = {}
        self.face_idle_engine = None
        self.motion_blur_state: dict = {}
        self.matting = None
        self.matting_worker = None
        self.hybrid_alpha_enabled = False
        self.image_restoration_mode = "off"
        self.captured_requests: list = []
        self.last_speech_pose: dict | None = None
        self.last_speech_pose_at: float = 0.0

        def _fake_render_array(request, use_lip_avatar=False, **kwargs):
            self.captured_requests.append(request)
            return np.zeros((8, 8, 3), dtype=np.uint8)

        self.render_array = _fake_render_array
        self.tick_idle_engine = types.MethodType(c.ChatbotPortraitServer.tick_idle_engine, self)
        self.fire_speech_blink_cues = types.MethodType(c.ChatbotPortraitServer.fire_speech_blink_cues, self)
        self.apply_speech_motion_blur = types.MethodType(
            c.ChatbotPortraitServer.apply_speech_motion_blur, self
        )
        self.matting_active = types.MethodType(c.ChatbotPortraitServer.matting_active, self)
        self.encode_image = c.ChatbotPortraitServer.encode_image
        self._remember_speech_pose = types.MethodType(c.ChatbotPortraitServer._remember_speech_pose, self)
        self.render_session_frame = types.MethodType(c.ChatbotPortraitServer.render_session_frame, self)
        self.session_frame_pose = types.MethodType(c.ChatbotPortraitServer.session_frame_pose, self)


class RenderSessionFramePoseParityTests(unittest.TestCase):
    """render_session_frame と session_frame_pose の二重実装が同じポーズを返すこと (項目6)。

    render_session_frame は実際には LivePortrait 推論 (self.render_array) を呼ぶが、
    ここではそれをスタブに差し替えて ExpressionRequest (回転パラメータ込み) だけを
    捕捉し、session_frame_pose が返す pitch/yaw/roll と突き合わせる。
    """

    def setUp(self):
        self.server = _FakeRenderServer()

    def test_speech_branch_matches_across_blend_window(self):
        session = make_session("speech-session", idle_emotion_mode="idle_fear", pose_prepare_ms=0.0)
        self.server.sessions[session.session_id] = session

        for t in (0.0, c.SPEECH_POSE_BLEND_SECONDS * 0.5, c.SPEECH_POSE_BLEND_SECONDS, c.SPEECH_POSE_BLEND_SECONDS * 2.0):
            self.server.render_session_frame(session.session_id, t, "JPEG")
            request = self.server.captured_requests[-1]
            pose = self.server.session_frame_pose(session.session_id, t)

            self.assertAlmostEqual(request.rotate_pitch, pose["pitch"], places=4, msg=f"t={t}")
            self.assertAlmostEqual(request.rotate_yaw, pose["yaw"], places=4, msg=f"t={t}")
            self.assertAlmostEqual(request.rotate_roll, pose["roll"], places=4, msg=f"t={t}")

    def test_prepare_branch_matches_when_pose_prepare_ms_is_explicit(self):
        # SPEECH_READY_PREPARE_SECONDS は 0 になったので通常セッションはこの分岐に
        # 入らないが、pose_prepare_ms を明示的に渡すセッション (song 等の将来利用も
        # 想定) では speech_prepare_pose_params 経路も両実装で一致する必要がある。
        session = make_session(
            "prepare-session", idle_emotion_mode="idle_joy", pose_prepare_ms=300.0
        )
        self.server.sessions[session.session_id] = session

        for t in (0.0, 0.15, 0.3):
            self.server.render_session_frame(session.session_id, t, "JPEG")
            request = self.server.captured_requests[-1]
            pose = self.server.session_frame_pose(session.session_id, t)

            self.assertAlmostEqual(request.rotate_pitch, pose["pitch"], places=4, msg=f"t={t}")
            self.assertAlmostEqual(request.rotate_yaw, pose["yaw"], places=4, msg=f"t={t}")
            self.assertAlmostEqual(request.rotate_roll, pose["roll"], places=4, msg=f"t={t}")


class SpeechPoseOffsetTests(unittest.TestCase):
    """発話ごとの規定ポーズオフセット (speech_pose_offset / ready_offset)。pitch は正が下向き。"""

    SETTINGS = dict(c.DEFAULT_IDLE_MOTION_SETTINGS)

    def test_negative_emotions_look_down_and_positive_look_up(self):
        for seed in ("a", "b", "c", "d", "e"):
            for emotion in c.SPEECH_POSE_DOWN_EMOTIONS:
                self.assertGreater(c.speech_pose_offset(emotion, seed, self.SETTINGS)["rotate_pitch"], 0.0)
            for emotion in c.SPEECH_POSE_UP_EMOTIONS:
                self.assertLess(c.speech_pose_offset(emotion, seed, self.SETTINGS)["rotate_pitch"], 0.0)

    def test_same_seed_is_stable_and_different_seed_differs(self):
        first = c.speech_pose_offset("joy", "session-1", self.SETTINGS)
        self.assertEqual(first, c.speech_pose_offset("joy", "session-1", self.SETTINGS))
        self.assertNotEqual(first, c.speech_pose_offset("joy", "session-2", self.SETTINGS))

    def test_jitter_stays_within_knobs_and_neutral_has_no_direction(self):
        for seed in map(str, range(50)):
            offset = c.speech_pose_offset(None, seed, self.SETTINGS)
            self.assertLessEqual(abs(offset["rotate_pitch"]), self.SETTINGS["speech_pose_jitter_pitch_deg"])
            self.assertLessEqual(abs(offset["rotate_yaw"]), self.SETTINGS["speech_pose_jitter_yaw_deg"])
            self.assertLessEqual(abs(offset["rotate_roll"]), self.SETTINGS["speech_pose_jitter_roll_deg"])

    def test_zero_knobs_disable_the_offset(self):
        self.assertEqual(
            c.speech_pose_offset("sadness", "x", {}),
            {"rotate_pitch": 0.0, "rotate_yaw": 0.0, "rotate_roll": 0.0},
        )

    def test_ready_offset_shifts_settled_pose_but_not_t_zero(self):
        offset = {"rotate_pitch": 2.0, "rotate_yaw": -1.5, "rotate_roll": 0.5}
        with IdleEmotionOverride("idle_normal"):
            settled_plain = c.speech_pose_params(t=c.SPEECH_POSE_BLEND_SECONDS, base_t=0.0, motion=make_motion())
            settled = c.speech_pose_params(
                t=c.SPEECH_POSE_BLEND_SECONDS, base_t=0.0, motion=make_motion(), ready_offset=offset
            )
            start_plain = c.speech_pose_params(t=0.0, base_t=0.0, motion=make_motion())
            start = c.speech_pose_params(t=0.0, base_t=0.0, motion=make_motion(), ready_offset=offset)

        # 小角なのでオイラー角の加算とほぼ一致する (交差項ぶんの誤差だけ許す)。
        for key, delta in offset.items():
            self.assertAlmostEqual(settled[key] - settled_plain[key], delta, delta=0.1)
            self.assertAlmostEqual(start[key], start_plain[key], places=4)  # t=0 は live のまま (スナップなし)

    def test_pitch_up_limit_caps_settled_pose_but_not_t_zero(self):
        up = {"rotate_pitch": -5.0, "rotate_yaw": 0.0, "rotate_roll": 0.0}
        with IdleEmotionOverride("idle_trust"):  # base pitch -3.0 -> ready -8.0
            settled = c.speech_pose_params(
                t=c.SPEECH_POSE_BLEND_SECONDS, base_t=0.0, motion=make_motion(), ready_offset=up, pitch_up_limit_deg=3.0
            )
            start_plain = c.speech_pose_params(t=0.0, base_t=0.0, motion=make_motion(rotate_pitch=-4.0))
            start = c.speech_pose_params(
                t=0.0, base_t=0.0, motion=make_motion(rotate_pitch=-4.0), ready_offset=up, pitch_up_limit_deg=3.0
            )
        self.assertAlmostEqual(settled["rotate_pitch"], -3.0, places=3)
        self.assertAlmostEqual(start["rotate_pitch"], start_plain["rotate_pitch"], places=4)  # live は切らない

    def test_frame_and_pose_paths_agree_with_pose_offset(self):
        server = _FakeRenderServer()
        session = make_session("offset-session", idle_emotion_mode=None)
        session.pose_offset = {"rotate_pitch": 2.0, "rotate_yaw": -1.5, "rotate_roll": 0.5}
        server.sessions[session.session_id] = session

        server.render_session_frame(session.session_id, 1.0, "JPEG")
        request = server.captured_requests[-1]
        pose = server.session_frame_pose(session.session_id, 1.0)
        self.assertAlmostEqual(request.rotate_pitch, pose["pitch"], places=4)
        self.assertAlmostEqual(request.rotate_yaw, pose["yaw"], places=4)
        self.assertAlmostEqual(request.rotate_roll, pose["roll"], places=4)


class SessionActionTests(unittest.TestCase):
    """SpeechSession.action は発話 (リップシンク) が終わってから再生されること。

    エンベロープ自体は tests/test_face_actions.py が見る。ここは時計の配線だけ。
    """

    D = fa.action_duration("action_wink")  # 全体の長さ (duration + hold)
    PEAK = fa.FACE_ACTIONS["action_wink"]["peak"]

    def setUp(self):
        self.server = _FakeRenderServer()
        self.now = 100.0
        patcher = mock.patch.object(c.time, "monotonic", lambda: self.now)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _request_at(self, session, t):
        self.server.render_session_frame(session.session_id, t, "JPEG")
        return self.server.captured_requests[-1]

    def test_wink_waits_for_speech_end_then_plays_by_wall_clock(self):
        session = make_session("wink-session", duration_ms=2000.0, idle_emotion_mode=None)
        session.action = "action_wink"
        self.server.sessions[session.session_id] = session

        self.assertEqual(self._request_at(session, 1.0).wink, 0.0)  # 発話中はウインクしない
        self.assertEqual(self._request_at(session, 2.0).wink, 0.0)  # 最終フレーム = action の t=0

        self.now += self.D / 2  # 発話終了後、idle 経路が壁時計で続きを引く
        self.assertAlmostEqual(c.current_action_params(self.server)["wink"], self.PEAK, places=3)

        self.now += self.D
        self.assertEqual(c.current_action_params(self.server), {})
        self.assertIsNone(self.server.last_action)

    def test_next_speech_without_action_cancels_wink(self):
        self.server.last_action = ("action_wink", self.D / 2, self.now)
        session = make_session("plain-session", idle_emotion_mode=None)
        self.server.sessions[session.session_id] = session

        self.assertEqual(self._request_at(session, 0.5).wink, 0.0)
        self.assertIsNone(self.server.last_action)

    def test_remaining_seconds_covers_rest_of_speech_plus_action(self):
        self.assertEqual(c.action_remaining_seconds(self.server), 0.0)  # action 無し

        self.server.last_action = ("action_wink", -0.5, self.now)  # 発話の残り 0.5 秒
        self.assertAlmostEqual(c.action_remaining_seconds(self.server), 0.5 + self.D)

        self.now += 0.5 + self.D / 2  # ウインクの途中
        self.assertAlmostEqual(c.action_remaining_seconds(self.server), self.D / 2)

        self.now += self.D  # 終了後は負にならない
        self.assertEqual(c.action_remaining_seconds(self.server), 0.0)



class DeferredSessionFrameTests(unittest.TestCase):
    """発話フレームも defer=True で仕上げたバイト列が同期版と同じになること (モーションブラーは
    ループ側の後処理で掛かる)。"""

    def test_deferred_session_frame_matches_sync(self):
        results = []
        for defer in (False, True):
            server = _FakeRenderServer()
            session = make_session("speech-session", pose_prepare_ms=0.0)
            server.sessions[session.session_id] = session
            frames = []
            for t in (0.5, 0.6):  # 2 枚目でモーションブラーの分岐を通す
                out = server.render_session_frame(session.session_id, t, "JPEG", defer=defer)
                frames.append((asyncio.run(out) if defer else out)[0])
            results.append(frames)
        self.assertEqual(results[0], results[1])


if __name__ == "__main__":
    unittest.main()
