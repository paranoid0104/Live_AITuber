"""
face_idle_engine.py
キャラクターの idle / 発話中の表情を「人間の無意識運動」5レイヤー合成でモデリングするエンジン。

GPU/HTTP に一切依存しない純 Python クラス。chatbot_api.py から
実時間 dt (壁時計の経過秒数、既存 idle_eye_last_time パターン) で
毎フレーム tick() を呼び出して使う。

レイヤー構成 (詳細は各 _tick_* メソッドのコメント参照):
  L1 呼吸               - rotate_pitch の周期的な揺れ (呼吸ごとに周期を再抽選)
  L2 姿勢マイクロシフト   - OU 過程の微小ドリフト + ポアソン「姿勢変え」イベント
  L3 注視シフト+頭部追従  - EyeMicroMotion (ドリフト+マイクロサッカード) を内包し、
                           その上に注視ターゲットの確率遷移と頭部追従を重ねる
  L4 瞬目 (一本化)        - ポアソン + 不応期 + ダブルブリンク + 注視シフト同期
  L5 表情微揺             - eyebrow_delta / smile_delta の OU 微揺

出力は常にデルタ値 (基準ポーズへの加算量)。感情ごとの静的な基準値
(pitch中心・eyebrow・blink基準など) はこのモジュールの責務ではなく、
呼び出し側 (chatbot_api.EMOTION_BASE_POSE 相当) が保持する。

速度: tick() 1回あたり 1ms 未満を目標 (20fps 描画の律速にならないこと)。
"""

from __future__ import annotations

import math
import random

from eye.eye_micromotion import EMOTION_EYE_PARAMS, EyeMicroMotion

# dt はここでクランプする。呼び出し側は生の壁時計差分をそのまま渡してよい。
MAX_DT = 0.25

# --- L1 呼吸 -----------------------------------------------------------
BREATH_PERIOD_RANGE = (3.2, 4.5)
BREATH_PITCH_AMPLITUDE_DEG = 0.4

# --- L2 姿勢マイクロシフト ------------------------------------------------
# OU (Ornstein-Uhlenbeck) 過程: dx = -theta*x*dt + sigma*sqrt(dt)*N(0,1)
# 定常標準偏差 = sigma / sqrt(2*theta)
# 2026-07-13: 「振れ幅そのまま・速さ半分」の要望で theta を 2.0→1.0 (時定数2倍)。
# 定常stdを保つため sigma は 1/sqrt(2) 倍にしてある。
POSTURE_YAW_OU_THETA = 1.0
POSTURE_YAW_OU_SIGMA = 0.42  # 定常std ≈ 0.3° (変更前と同じ)
POSTURE_ROLL_OU_THETA = 1.0
POSTURE_ROLL_OU_SIGMA = 0.21  # 定常std ≈ 0.15° (変更前と同じ)
POSTURE_EVENT_MEAN_INTERVAL_S = 35.0
POSTURE_YAW_RANGE_DEG = (1.0, 4.0)
POSTURE_ROLL_RANGE_DEG = (-1.0, 1.0)
POSTURE_PITCH_RANGE_DEG = (-0.8, 0.8)
POSTURE_SADNESS_PITCH_BIAS_DEG = 1.0  # 下向きに追加バイアス
POSTURE_TRANSITION_DUR_RANGE = (0.8, 1.5)

# --- L3 注視シフト+頭部追従 ------------------------------------------------
# EyeMicroMotion の arcmin 出力 -> pupil 単位への変換係数。
# 2026-07-13: 0.03 ではモニター上で瞳の微振動が視認できなかったため 3 倍に増量。
PUPIL_PER_ARCMIN = 0.09
GAZE_SHIFT_INTERVAL_RANGE = (2.0, 6.0)
GAZE_TRANSITION_DUR_S = 0.1  # サッカード的な速い遷移
GAZE_LARGE_SHIFT_THRESHOLD = 0.3  # これを超えたら「大シフト」(瞬目同期・頭部追従の対象)
HEAD_FOLLOW_DELAY_RANGE = (0.3, 0.6)
HEAD_FOLLOW_RATIO_RANGE = (0.25, 0.40)
HEAD_FOLLOW_TRANSITION_DUR_S = 0.3
HEAD_FOLLOW_DEG_PER_PUPIL = 6.0

GAZE_TARGET_RANGES = {
    "direct": {"x": (0.0, 0.0), "y": (0.0, 0.0)},
    "wander": {"x": (-0.35, 0.35), "y": (-0.25, 0.25)},
    "avert_down": {"x": (-0.15, 0.15), "y": (0.35, 0.6)},
    "avert_side": {"x": (0.4, 0.7), "y": (-0.1, 0.1)},  # x の符号は個別に決める
    "up": {"x": (-0.15, 0.15), "y": (-0.6, -0.35)},
}

# --- L4 瞬目 -----------------------------------------------------------
BLINK_BASE_RATE_PER_MIN = 17.0
BLINK_REFRACTORY_S = 0.4
BLINK_CLOSE_S = 0.08
BLINK_OPEN_S = 0.12
BLINK_DOUBLE_PROB = 0.12
BLINK_DOUBLE_DELAY_S = 0.25
BLINK_GAZE_SYNC_PROB = 0.35
BLINK_FULL_CLOSE_VALUE = -20.0
# 発話中の「最後の瞬きから最長で何秒あけないか」の上限 (speech_blink_max_gap_s) に
# かけるゆらぎ幅 (±25%)。瞬目間隔が指数分布 (裾が重い) なので、自発頻度を上げるだけでは
# 「長い文の途中で1回も瞬かない」を減らしきれない。cue (blink_cues) だけに寄せても
# 文頭・文末に機械的に集中してしまうため、この上限ルールで裾を切る。
SPEECH_BLINK_MAX_GAP_JITTER = 0.25

# --- L5 表情微揺 ---------------------------------------------------------
EYEBROW_OU_THETA = 1.5
EYEBROW_OU_SIGMA = 1.0
SMILE_OU_THETA = 1.5
SMILE_OU_SIGMA = 0.04

# --- 感情別変調テーブル ---------------------------------------------------
# breath_period_mult / breath_amp_mult : L1 の周期・振幅倍率
# posture_interval_mult                : L2 姿勢変えイベントの平均間隔倍率
# blink_rate_mult / blink_timescale_mult: L4 の頻度倍率・開閉タイミング倍率
# gaze_dist                            : L3 注視ターゲットの確率分布 (合計1.0に正規化して使用)
_DEFAULT_GAZE_DIST = {"direct": 0.35, "wander": 0.35, "avert_down": 0.1, "avert_side": 0.1, "up": 0.1}


def _profile(**overrides) -> dict:
    base = dict(
        breath_period_mult=1.0,
        breath_amp_mult=1.0,
        posture_interval_mult=1.0,
        blink_rate_mult=1.0,
        blink_timescale_mult=1.0,
        gaze_dist=dict(_DEFAULT_GAZE_DIST),
    )
    base.update(overrides)
    return base


EMOTION_MOTION_PROFILES = {
    "normal": _profile(),
    "joy": _profile(
        breath_period_mult=0.85,
        blink_rate_mult=0.75,
        gaze_dist={"direct": 0.60, "wander": 0.30, "avert_down": 0.03, "avert_side": 0.03, "up": 0.04},
    ),
    "sadness": _profile(
        breath_period_mult=1.5,
        breath_amp_mult=1.3,
        posture_interval_mult=55.0 / 35.0,
        blink_timescale_mult=1.6,
        gaze_dist={"avert_down": 0.50, "direct": 0.15, "wander": 0.15, "avert_side": 0.10, "up": 0.10},
    ),
    "anger": _profile(),
    "disgust": _profile(),
    "surprise": _profile(breath_period_mult=0.6, breath_amp_mult=0.6),
    "fear": _profile(
        breath_period_mult=0.6,
        breath_amp_mult=0.6,
        posture_interval_mult=18.0 / 35.0,
        blink_rate_mult=1.4,
        gaze_dist={"avert_side": 0.50, "direct": 0.15, "wander": 0.15, "avert_down": 0.10, "up": 0.10},
    ),
    "trust": _profile(),
    "anticipation": _profile(
        posture_interval_mult=18.0 / 35.0,
        blink_rate_mult=1.4,
        gaze_dist={"up": 0.30, "direct": 0.25, "wander": 0.25, "avert_down": 0.10, "avert_side": 0.10},
    ),
}
EMOTION_LABELS = tuple(key for key in EMOTION_MOTION_PROFILES if key != "normal")
_SMOOTHED_PROFILE_KEYS = (
    "breath_period_mult",
    "breath_amp_mult",
    "posture_interval_mult",
    "blink_rate_mult",
    "blink_timescale_mult",
)
_EYE_MICRO_EMOTION_ALIAS = {"normal": "trust"}


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def _smoothstep(x: float) -> float:
    x = _clamp01(x)
    return x * x * (3.0 - 2.0 * x)


def _lerp(a: float, b: float, w: float) -> float:
    return a + (b - a) * w


class FaceIdleEngine:
    """5レイヤー idle モーション合成エンジン。

    使い方:
        engine = FaceIdleEngine(rng=random.Random(seed))
        engine.set_emotion("joy")
        delta = engine.tick(dt)
        # delta: rotate_pitch/rotate_yaw/rotate_roll/pupil_x/pupil_y/blink/
        #        eyebrow_delta/smile_delta のデルタ値 dict
    """

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng if rng is not None else random.Random()
        self.time = 0.0  # tick() で積算する内部シミュレーション時刻 (テスト/解析用)
        self.blink_log: list[tuple[float, bool]] = []  # [(発火時刻, ダブルブリンク2発目か), ...]

        # 外部から設定可能なスケール (idle_motion_settings.json 由来)
        self.motion_scale = 1.0
        self.blink_rate_scale = 1.0
        self.gaze_scale = 1.0

        # 発話中フラグ + 発話中の瞬目頻度倍率 (chatbot_api.tick_idle_engine から設定)
        self.speaking = False
        self.speech_blink_rate_mult = 1.0
        # 発話中「最後の瞬きからこの秒数以上あけない」上限 (0 以下で無効)。
        # エンジンの既定は無効 (=既存の挙動・既存テストを一切変えない)。
        # chatbot_api.tick_idle_engine が speech_blink_max_gap_sec 設定から渡す。
        self.speech_blink_max_gap_s = 0.0

        self._emotion = "normal"
        self._profile = dict(EMOTION_MOTION_PROFILES["normal"])
        self._profile_target = dict(self._profile)

        # --- L1 呼吸 ---
        self._breath_phase = self.rng.uniform(0.0, 2 * math.pi)
        self._breath_period_base = self.rng.uniform(*BREATH_PERIOD_RANGE)
        self._breath_pitch = 0.0

        # --- L2 姿勢マイクロシフト ---
        self._posture_yaw_ou = 0.0
        self._posture_roll_ou = 0.0
        self._posture_prev = {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}
        self._posture_target = {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}
        self._posture_base = {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}
        self._posture_transitioning = False
        self._posture_transition_t = 0.0
        self._posture_transition_dur = 1.0
        self._posture_next_event_t = self._draw_posture_interval()
        self._posture_event_count = 0
        self._posture_pitch_out = 0.0
        self._posture_yaw_out = 0.0
        self._posture_roll_out = 0.0

        # --- L3 注視シフト+頭部追従 ---
        self._eye_micro = EyeMicroMotion(emotion="trust", seed=self.rng.randint(0, 2**31 - 1))
        self._gaze_bias_prev = {"x": 0.0, "y": 0.0}
        self._gaze_bias_target = {"x": 0.0, "y": 0.0}
        self._gaze_bias_current = {"x": 0.0, "y": 0.0}
        self._gaze_transitioning = False
        self._gaze_transition_t = 0.0
        self._gaze_next_shift_t = self.rng.uniform(*GAZE_SHIFT_INTERVAL_RANGE)
        self._gaze_last_shift_large = False
        self._fear_side_sign = 1.0
        self._head_follow_delay_remaining: float | None = None
        self._head_follow_amount_deg = 0.0
        self._head_follow_prev_deg = 0.0
        self._head_follow_target_deg = 0.0
        self._head_follow_transitioning = False
        self._head_follow_transition_t = 0.0
        self._head_follow_out_deg = 0.0
        self._pupil_x = 0.0
        self._pupil_y = 0.0

        # --- L4 瞬目 ---
        self._blink_state = "idle"  # idle / closing / opening
        self._blink_timer = 0.0
        self._blink_close_dur = BLINK_CLOSE_S
        self._blink_open_dur = BLINK_OPEN_S
        self._blink_refractory = 0.0
        self._blink_next_t = self._draw_blink_interval()
        self._double_blink_pending: float | None = None
        self._blink_value = 0.0
        self._blink_count = 0
        self._double_blink_count = 0
        self.requested_blink_count = 0  # request_blink() で発火した回数 (cue 由来の集計用)
        self.gap_blink_count = 0  # speech_blink_max_gap_s 上限に引っかかって発火した回数
        self._last_blink_time = 0.0
        self._speech_gap_cap: float | None = None
        # self.rng とは別系列 (self.rng の消費順を変えると seed 固定の既存統計テストが壊れるため)。
        self._speech_gap_rng = random.Random(20260917)

        # --- L5 表情微揺 ---
        self._eyebrow_delta = 0.0
        self._smile_delta = 0.0

    # ------------------------------------------------------------------
    # 公開 API
    # ------------------------------------------------------------------
    def set_emotion(self, label: str | None) -> None:
        key = label if label in EMOTION_MOTION_PROFILES else "normal"
        self._emotion = key
        self._profile_target = EMOTION_MOTION_PROFILES[key]
        mapped = _EYE_MICRO_EMOTION_ALIAS.get(key, key if key in EMOTION_EYE_PARAMS else "trust")
        self._eye_micro.set_emotion(mapped)

    def tick(self, dt: float) -> dict:
        dt = max(0.0, min(MAX_DT, float(dt)))
        if dt > 0.0:
            self.time += dt
            self._smooth_profile(dt)
            self._tick_breathing(dt)
            self._tick_posture(dt)
            self._tick_gaze(dt)
            self._tick_blink(dt)
            self._tick_expression(dt)
        return self._compose_output()

    # ------------------------------------------------------------------
    # 内部: 感情プロファイルの指数平滑
    # ------------------------------------------------------------------
    def _smooth_profile(self, dt: float) -> None:
        tau = 0.4
        a = 1.0 - math.exp(-dt / tau)
        for key in _SMOOTHED_PROFILE_KEYS:
            self._profile[key] = _lerp(self._profile[key], self._profile_target[key], a)

    # ------------------------------------------------------------------
    # L1 呼吸: pitch の周期揺れ。周期は毎呼吸ごとに再抽選する。
    # ------------------------------------------------------------------
    def _tick_breathing(self, dt: float) -> None:
        period = max(0.2, self._breath_period_base * self._profile["breath_period_mult"])
        amplitude = BREATH_PITCH_AMPLITUDE_DEG * self._profile["breath_amp_mult"] * self.motion_scale
        self._breath_phase += dt * (2.0 * math.pi / period)
        if self._breath_phase >= 2.0 * math.pi:
            self._breath_phase -= 2.0 * math.pi
            self._breath_period_base = self.rng.uniform(*BREATH_PERIOD_RANGE)
        self._breath_pitch = amplitude * math.sin(self._breath_phase)

    # ------------------------------------------------------------------
    # L2 姿勢マイクロシフト:
    #   (a) 常時 OU 過程で yaw/roll に微小ドリフト
    #   (b) ポアソンで「姿勢変え」イベント。新基準へ smoothstep 遷移し、
    #       次のイベントまでその姿勢に留まる。
    # ------------------------------------------------------------------
    def _draw_posture_interval(self) -> float:
        mean = POSTURE_EVENT_MEAN_INTERVAL_S * self._profile["posture_interval_mult"]
        return self.rng.expovariate(1.0 / max(0.1, mean))

    def _tick_posture(self, dt: float) -> None:
        # (a) OU ドリフト (常時)
        self._posture_yaw_ou += (
            -POSTURE_YAW_OU_THETA * self._posture_yaw_ou * dt
            + POSTURE_YAW_OU_SIGMA * math.sqrt(dt) * self.rng.gauss(0.0, 1.0)
        )
        self._posture_roll_ou += (
            -POSTURE_ROLL_OU_THETA * self._posture_roll_ou * dt
            + POSTURE_ROLL_OU_SIGMA * math.sqrt(dt) * self.rng.gauss(0.0, 1.0)
        )

        # (b) 姿勢変えイベント
        if not self._posture_transitioning:
            self._posture_next_event_t -= dt
            if self._posture_next_event_t <= 0.0:
                self._start_posture_transition()

        if self._posture_transitioning:
            self._posture_transition_t += dt
            alpha = min(1.0, self._posture_transition_t / self._posture_transition_dur)
            s = _smoothstep(alpha)
            for key in ("pitch", "yaw", "roll"):
                self._posture_base[key] = _lerp(self._posture_prev[key], self._posture_target[key], s)
            if alpha >= 1.0:
                self._posture_transitioning = False
                self._posture_base = dict(self._posture_target)
                self._posture_next_event_t = self._draw_posture_interval()

        self._posture_pitch_out = self._posture_base["pitch"] * self.motion_scale
        self._posture_yaw_out = (self._posture_base["yaw"] + self._posture_yaw_ou) * self.motion_scale
        self._posture_roll_out = (self._posture_base["roll"] + self._posture_roll_ou) * self.motion_scale

    def _start_posture_transition(self) -> None:
        self._posture_prev = dict(self._posture_base)
        new_yaw = self.rng.uniform(*POSTURE_YAW_RANGE_DEG) * self.rng.choice((-1.0, 1.0))
        new_roll = self.rng.uniform(*POSTURE_ROLL_RANGE_DEG)
        new_pitch = self.rng.uniform(*POSTURE_PITCH_RANGE_DEG)
        if self._emotion == "sadness":
            new_pitch += POSTURE_SADNESS_PITCH_BIAS_DEG
        self._posture_target = {"pitch": new_pitch, "yaw": new_yaw, "roll": new_roll}
        self._posture_transition_dur = self.rng.uniform(*POSTURE_TRANSITION_DUR_RANGE)
        self._posture_transition_t = 0.0
        self._posture_transitioning = True
        self._posture_event_count += 1

    # ------------------------------------------------------------------
    # L3 注視シフト+頭部追従
    # ------------------------------------------------------------------
    def _pick_gaze_category(self) -> str:
        dist = self._profile_target["gaze_dist"]
        total = sum(dist.values()) or 1.0
        roll = self.rng.random() * total
        acc = 0.0
        for category, weight in dist.items():
            acc += weight
            if roll <= acc:
                return category
        return next(iter(dist))

    def _draw_gaze_target(self, category: str) -> tuple[float, float]:
        ranges = GAZE_TARGET_RANGES[category]
        x = self.rng.uniform(*ranges["x"])
        y = self.rng.uniform(*ranges["y"])
        if category == "avert_side":
            if self._emotion == "fear":
                # 左右交互の警戒: 直前と逆側へ
                sign = -self._fear_side_sign
                self._fear_side_sign = sign
            else:
                sign = self.rng.choice((-1.0, 1.0))
            x = abs(x) * sign
        return x, y

    def _tick_gaze(self, dt: float) -> None:
        # EyeMicroMotion によるドリフト+マイクロサッカード (arcmin)
        micro_x_arcmin, micro_y_arcmin = self._eye_micro.update(dt)
        micro_x = micro_x_arcmin * PUPIL_PER_ARCMIN * self.gaze_scale
        micro_y = micro_y_arcmin * PUPIL_PER_ARCMIN * self.gaze_scale

        # 注視ターゲットの確率遷移
        self._gaze_next_shift_t -= dt
        if self._gaze_next_shift_t <= 0.0:
            category = self._pick_gaze_category()
            tx, ty = self._draw_gaze_target(category)
            self._gaze_bias_prev = dict(self._gaze_bias_current)
            self._gaze_bias_target = {"x": tx, "y": ty}
            self._gaze_transition_t = 0.0
            self._gaze_transitioning = True
            shift_magnitude = math.hypot(
                tx - self._gaze_bias_current["x"], ty - self._gaze_bias_current["y"]
            )
            self._gaze_last_shift_large = shift_magnitude > GAZE_LARGE_SHIFT_THRESHOLD
            self._gaze_next_shift_t = self.rng.uniform(*GAZE_SHIFT_INTERVAL_RANGE)

            follow_delay = self.rng.uniform(*HEAD_FOLLOW_DELAY_RANGE)
            follow_ratio = self.rng.uniform(*HEAD_FOLLOW_RATIO_RANGE)
            dx_deg = (tx - self._gaze_bias_current["x"]) * HEAD_FOLLOW_DEG_PER_PUPIL
            self._head_follow_pending_amount = dx_deg * follow_ratio
            self._head_follow_delay_remaining = follow_delay
        else:
            self._gaze_last_shift_large = False

        if self._gaze_transitioning:
            self._gaze_transition_t += dt
            alpha = min(1.0, self._gaze_transition_t / GAZE_TRANSITION_DUR_S)
            s = _smoothstep(alpha)
            self._gaze_bias_current = {
                "x": _lerp(self._gaze_bias_prev["x"], self._gaze_bias_target["x"], s),
                "y": _lerp(self._gaze_bias_prev["y"], self._gaze_bias_target["y"], s),
            }
            if alpha >= 1.0:
                self._gaze_transitioning = False
                self._gaze_bias_current = dict(self._gaze_bias_target)

        bias_x = self._gaze_bias_current["x"] * self.gaze_scale
        bias_y = self._gaze_bias_current["y"] * self.gaze_scale
        self._pupil_x = micro_x + bias_x
        self._pupil_y = micro_y + bias_y

        # 頭部追従: 注視シフトの 0.3〜0.6s 後に yaw をシフト量の 25〜40% だけ追従
        if self._head_follow_delay_remaining is not None:
            self._head_follow_delay_remaining -= dt
            if self._head_follow_delay_remaining <= 0.0:
                self._head_follow_prev_deg = self._head_follow_out_deg
                self._head_follow_target_deg = self._head_follow_pending_amount
                self._head_follow_transition_t = 0.0
                self._head_follow_transitioning = True
                self._head_follow_delay_remaining = None

        if self._head_follow_transitioning:
            self._head_follow_transition_t += dt
            alpha = min(1.0, self._head_follow_transition_t / HEAD_FOLLOW_TRANSITION_DUR_S)
            s = _smoothstep(alpha)
            self._head_follow_out_deg = _lerp(self._head_follow_prev_deg, self._head_follow_target_deg, s)
            if alpha >= 1.0:
                self._head_follow_transitioning = False
                self._head_follow_out_deg = self._head_follow_target_deg

    # ------------------------------------------------------------------
    # L4 瞬目: ポアソン + 不応期 + ダブルブリンク + 注視シフト同期
    # ------------------------------------------------------------------
    def _draw_blink_interval(self) -> float:
        # blink_timescale_mult は瞬目の「間隔」にも及ぶ (sadness は全体的にゆっくり、
        # fear/anticipation の頻度アップは blink_rate_mult 側で表現)。
        rate_per_sec = (
            (BLINK_BASE_RATE_PER_MIN / 60.0)
            * self._profile["blink_rate_mult"]
            * self.blink_rate_scale
            / max(1e-6, self._profile["blink_timescale_mult"])
        )
        rate_per_sec = max(rate_per_sec, 1e-6)
        return self.rng.expovariate(rate_per_sec)

    def _start_blink(self, is_second: bool = False) -> None:
        timescale = self._profile["blink_timescale_mult"]
        self._blink_state = "closing"
        self._blink_timer = 0.0
        self._blink_close_dur = BLINK_CLOSE_S * timescale
        self._blink_open_dur = BLINK_OPEN_S * timescale
        self._blink_refractory = BLINK_REFRACTORY_S * timescale
        self._blink_count += 1
        self.blink_log.append((self.time, is_second))
        # 発話中の上限ギャップ (speech_blink_max_gap_s) の起点をリセットする。
        # cue 由来・自発・ダブルブリンクのどれでも瞬きが起きたら次回分を引き直す。
        self._last_blink_time = self.time
        self._speech_gap_cap = None
        if not is_second and self.rng.random() < BLINK_DOUBLE_PROB:
            self._double_blink_pending = BLINK_DOUBLE_DELAY_S
            self._double_blink_count += 1
        else:
            self._double_blink_pending = None

    def request_blink(self) -> bool:
        """発話の句切れ cue (speech_head_motion.blink_cues) から呼ばれる瞬目リクエスト。

        idle 状態かつ不応期明け・ダブルブリンク待ちでない時だけ瞬きを開始し、
        次の自発的な瞬目間隔を引き直して True を返す。まばたき中・不応期中・
        ダブルブリンク待ちなら何もせず False (cue は捨てる。不応期を無視した
        二重瞬きを避けるため既存の状態機械をそのまま尊重する)。
        """
        if self._blink_state != "idle" or self._blink_refractory > 0.0 or self._double_blink_pending is not None:
            return False
        self._start_blink()
        self._blink_next_t = self._draw_blink_interval()
        self.requested_blink_count += 1
        return True

    def _tick_blink(self, dt: float) -> None:
        if self._blink_refractory > 0.0:
            self._blink_refractory = max(0.0, self._blink_refractory - dt)

        # ダブルブリンク2発目のスケジュール (不応期を意図的にバイパスする)
        if self._double_blink_pending is not None:
            self._double_blink_pending -= dt
            if self._double_blink_pending <= 0.0:
                self._double_blink_pending = None
                self._start_blink(is_second=True)

        if self._blink_state == "idle":
            if self.speaking:
                self._blink_next_t -= dt * self.speech_blink_rate_mult
            else:
                self._blink_next_t -= dt
            trigger = self._blink_next_t <= 0.0
            # 発話中の上限ギャップ: 瞬目間隔は指数分布 (裾が重い) なので、自発頻度を
            # 上げるだけでは「長い文の間ずっと瞬かない」を減らしきれない。最後の瞬きから
            # 一定秒数 (±ゆらぎ) 以上あいたら強制的に trigger する。speaking=False や
            # max_gap<=0 のときはこのブロック自体を通らないので、以降の self.rng
            # 消費順は従来と完全に同一。
            gap_capped_trigger = False
            if self.speaking and self.speech_blink_max_gap_s > 0.0:
                if self._speech_gap_cap is None:
                    self._speech_gap_cap = self.speech_blink_max_gap_s * self._speech_gap_rng.uniform(
                        1.0 - SPEECH_BLINK_MAX_GAP_JITTER, 1.0 + SPEECH_BLINK_MAX_GAP_JITTER
                    )
                if not trigger and self.time - self._last_blink_time >= self._speech_gap_cap:
                    trigger = True
                    gap_capped_trigger = True
            gaze_sync_trigger = (
                not trigger
                and self._gaze_last_shift_large
                and self._blink_refractory <= 0.0
                and self.rng.random() < BLINK_GAZE_SYNC_PROB
            )
            if (trigger or gaze_sync_trigger) and self._blink_refractory <= 0.0:
                self._start_blink()
                self._blink_next_t = self._draw_blink_interval()
                if gap_capped_trigger:
                    self.gap_blink_count += 1
            elif trigger:
                # 不応期中でトリガ条件は満たしたが発火できなかった場合は
                # 次の判定まで少し待ってから再抽選する。
                self._blink_next_t = max(self._blink_next_t, 0.02)
        else:
            self._advance_blink_envelope(dt)

    def _advance_blink_envelope(self, dt: float) -> None:
        self._blink_timer += dt
        if self._blink_state == "closing":
            alpha = min(1.0, self._blink_timer / max(1e-6, self._blink_close_dur))
            self._blink_value = BLINK_FULL_CLOSE_VALUE * _smoothstep(alpha)
            if alpha >= 1.0:
                self._blink_state = "opening"
                self._blink_timer = 0.0
        elif self._blink_state == "opening":
            alpha = min(1.0, self._blink_timer / max(1e-6, self._blink_open_dur))
            self._blink_value = BLINK_FULL_CLOSE_VALUE * (1.0 - _smoothstep(alpha))
            if alpha >= 1.0:
                self._blink_state = "idle"
                self._blink_value = 0.0
                self._blink_timer = 0.0

    # ------------------------------------------------------------------
    # L5 表情微揺: eyebrow_delta / smile_delta の OU 微揺
    # ------------------------------------------------------------------
    def _tick_expression(self, dt: float) -> None:
        self._eyebrow_delta += (
            -EYEBROW_OU_THETA * self._eyebrow_delta * dt
            + EYEBROW_OU_SIGMA * math.sqrt(dt) * self.rng.gauss(0.0, 1.0)
        )
        self._smile_delta += (
            -SMILE_OU_THETA * self._smile_delta * dt
            + SMILE_OU_SIGMA * math.sqrt(dt) * self.rng.gauss(0.0, 1.0)
        )

    # ------------------------------------------------------------------
    def _compose_output(self) -> dict:
        return {
            "rotate_pitch": self._breath_pitch + self._posture_pitch_out,
            "rotate_yaw": self._posture_yaw_out + self._head_follow_out_deg,
            "rotate_roll": self._posture_roll_out,
            "pupil_x": self._pupil_x,
            "pupil_y": self._pupil_y,
            "blink": self._blink_value,
            "eyebrow_delta": self._eyebrow_delta * self.motion_scale,
            "smile_delta": self._smile_delta * self.motion_scale,
        }


# --- 最終クランプ (chatbot_api 側でも同じ値を使うため公開しておく) ---------
FINAL_POSE_CLAMP = {
    "rotate_pitch": (-10.0, 10.0),
    "rotate_yaw": (-16.0, 16.0),
    "rotate_roll": (-20.0, 20.0),
    "pupil_x": (-6.0, 6.0),
    "pupil_y": (-6.0, 6.0),
    "blink": (-20.0, 0.0),
    "eyebrow": (-30.0, 10.0),
    "smile": (-1.0, 1.0),
}


def clamp_final_pose(params: dict) -> dict:
    """合成後の最終ポーズを一元的にクランプする。

    pupil_x/pupil_y は pointer-gaze 用の ±1.8/±1.2 とは別に、感情表現用として
    ±6.0 の安全上限を適用する (旧プロファイルの pupil±5 が突き抜けるバグの解消)。
    """
    clamped = dict(params)
    for key, (lo, hi) in FINAL_POSE_CLAMP.items():
        if key in clamped:
            value = float(clamped[key])
            clamped[key] = lo if value < lo else (hi if value > hi else value)
    return clamped
