"""発話中の頭部モーション: 音声 RMS エンベロープ駆動の頷き。

Extracted as its own module (chatbot_api.py と同じ分割方針: pose_math / lipsync に
続く独立モジュール)。純関数のみで、chatbot_api には依存しない。

背景: 当初はテキストの母音列 (viseme timeline) に連動させる案があったが、
lipsync.build_viseme_timeline は音量情報を持たない (母音種別を発話時間に等間隔で
並べているだけ) ため、これに連動させると音節レート (~7Hz) で頷き続けてしまい
不自然になる。代わりに実音声の RMS エンベロープを信号源にする。

4関数:
  - audio_envelope(audio_path): 音声 -> 20ms ホップの正規化 RMS エンベロープ (0..1)。
  - build_head_motion(env, seed): エンベロープ -> 3軸のデルタ曲線 (deg, 50Hz)。
  - sample_head_motion(curve, t): 曲線を時刻 t で線形補間してサンプルする。
  - blink_cues(env, seed): エンベロープ -> 瞬目のきっかけ時刻 (発話内秒) のリスト。
    face_idle_engine.FaceIdleEngine.request_blink() を呼ぶタイミングを事前計算する
    (発話中の瞬目を声の切れ目に合わせるための cue。実際の瞬目状態機械はエンジン側
    1箇所のみ、ここでは「いつ頼むか」だけを決める)。

curve の各キーは "rotate_pitch" / "rotate_yaw" / "rotate_roll" (np.ndarray、
HOP_SECONDS 間隔)。pitch は正 = 下向き (頷き方向。face_idle_engine.py の
POSTURE_SADNESS_PITCH_BIAS_DEG コメント「下向きに追加バイアス」で確認済み)。
"""

import math
import random

import numpy as np
from pydub import AudioSegment

# --- 共通 ---
# エンベロープ/曲線とも 50Hz (20ms ホップ) で揃える。両者のサンプル数が一致するので
# build_head_motion 側でのリサンプリングが不要になる。
HOP_SECONDS = 0.02

# --- audio_envelope 用 ---
# このパーセンタイルを超える値は「その発話内で特に大きい部分」とみなして 1.0 に
# クリップする (ワンオフの音割れに引きずられないための頑健な正規化)。
ENVELOPE_NORMALIZE_PERCENTILE = 95.0
# 95パーセンタイルの RMS がこれ以下ならその発話は実質無音とみなす。
ENVELOPE_SILENT_FLOOR = 1e-6

# --- 頷き (pitch) 用 ---
# アクセント検出: 速い LPF - 遅い LPF (立ち上がりの強調)。
FAST_LPF_TAU_SECONDS = 0.06
SLOW_LPF_TAU_SECONDS = 0.5
# アクセント信号を頷きカーブへ整形する 2 段 LPF の時定数
# (臨界減衰バネ相当。速度不連続 <- max(0, ...) のキンク を丸める)。
NOD_LPF_TAU_SECONDS = 0.18
# accent (0..1 レンジのエンベロープ由来、typ. 0.1-0.4 程度) を deg に持ち上げる係数。
# 実音声 (tts_distill/phase4_samples) で調整済み (最終報告参照)。
NOD_GAIN = 8.0
# 頷きの最大振幅 (deg)。
NOD_DEG = 2.2

# --- 句ごとの向き (yaw/roll) 用 ---
# この RMS を下回る区間を無音とみなす。
SILENCE_ENVELOPE_THRESHOLD = 0.08
# この秒数以上無音が続いたら「次に声が出た瞬間」を句頭として扱う。
SILENCE_MIN_SECONDS = 0.12
# 向きを変えてから次に変えるまでの最小間隔。間 (ま) の多い発話で無音明けのたびに
# 左右反転すると 0.6〜1s おきに首を振る「イヤイヤ」になる (実音声 Fear_w07_1 で確認)。
PHRASE_MIN_INTERVAL_SECONDS = 1.6
# 発話終端までこの秒数を切ったら向きを変えない。直後に文末フェードアウト
# (chatbot_api.SPEECH_MOTION_FADE_OUT_SECONDS) で 0 へ戻るので、反転しかけて戻る無駄な往復になる。
PHRASE_MIN_TAIL_SECONDS = 1.0
# 句頭で引く yaw 目標の範囲 (deg)。
PHRASE_YAW_MIN_DEG = 0.8
PHRASE_YAW_MAX_DEG = 2.0
# 直前の句と逆向きになりやすくする確率。
PHRASE_YAW_FLIP_PROBABILITY = 0.7
# yaw に連動する roll の係数 + ランダムなジッタ幅 (deg)。
PHRASE_ROLL_FROM_YAW = -0.3
PHRASE_ROLL_JITTER_DEG = 0.6
# yaw/roll 目標への遷移にかける 2 段 LPF の時定数 (句の間は「留まる」)。
PHRASE_ORIENT_LPF_TAU_SECONDS = 0.22

# --- 頷きへの yaw/roll 混入 (純 pitch ではなく体ごと傾く感じを出す) ---
NOD_TO_YAW_MIX = 0.2
NOD_TO_ROLL_MIX = 0.13

# --- blink_cues 用 (発話中の瞬目リクエストのきっかけ時刻) ---
# 話し始め・句の切れ目・文末それぞれを cue にする確率。発話中の瞬目の主役は
# face_idle_engine の自発瞬目 + speech_blink_max_gap_s (上限ギャップ、瞬目間隔の
# 裾を切る) であり、この cue は「声の切れ目に瞬きを寄せる」味付け程度に留める
# (確率を高くしすぎると文頭・文末で機械的に瞬く不自然さが出るため、低め)。
# tts_distill/phase4_samples(_e100/_e300) 126本・emotion=normal/joy 合計20分x2の
# オフラインシミュレーションで speech_blink_rate_mult=0.5 / speech_blink_max_gap_sec=4.0
# とセットで調整済み。
BLINK_CUE_ONSET_PROB = 0.15
BLINK_CUE_PAUSE_PROB = 0.10
BLINK_CUE_END_PROB = 0.25
# 話し始め cue の時刻 (発話内秒)。
BLINK_CUE_ONSET_SECONDS = 0.05
# 文末 cue は発話終端のこの秒数手前。
BLINK_CUE_END_LEAD_SECONDS = 0.15
# 文末 cue が直前の cue とこれ未満に近接する場合、文末側を落とす (不応期に埋もれて
# 無駄になるのを避ける)。
BLINK_CUE_MIN_GAP_SECONDS = 0.4


def _one_pole_lpf(x: np.ndarray, tau: float) -> np.ndarray:
    """1次 LPF (y += (x - y) * (1 - exp(-hop/tau))) を素直なループで適用する。

    発話1本あたり数百サンプル程度なので Python ループで十分。初期値は 0
    (曲線の先頭が必ず 0 から始まる = build_head_motion の要件)。
    """
    alpha = 1.0 - math.exp(-HOP_SECONDS / tau)
    y = np.empty_like(x, dtype=np.float64)
    prev = 0.0
    for i in range(len(x)):
        prev += (x[i] - prev) * alpha
        y[i] = prev
    return y


def _two_stage_lpf(x: np.ndarray, tau: float) -> np.ndarray:
    """2段 1次 LPF (臨界減衰バネ相当)。速度不連続のない滑らかな遷移にする。"""
    return _one_pole_lpf(_one_pole_lpf(x, tau), tau)


def audio_envelope(audio_path: str) -> np.ndarray:
    """音声ファイル -> 20ms ホップの RMS エンベロープ (0..1、発話内 95%点で正規化)。

    無音またはデコード失敗の場合は空配列を返す。
    """
    try:
        audio = AudioSegment.from_file(audio_path).set_channels(1)
        samples = np.array(audio.get_array_of_samples(), dtype=np.float64)
    except Exception as exc:
        print(f"audio_envelope: failed to decode {audio_path}: {exc}")
        return np.array([], dtype=np.float64)

    if samples.size == 0 or audio.frame_rate <= 0:
        return np.array([], dtype=np.float64)

    full_scale = float(1 << (8 * audio.sample_width - 1))
    samples /= full_scale

    hop_len = max(1, int(round(audio.frame_rate * HOP_SECONDS)))
    n_hops = len(samples) // hop_len
    if n_hops <= 0:
        return np.array([], dtype=np.float64)

    trimmed = samples[: n_hops * hop_len].reshape(n_hops, hop_len)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1))

    peak = float(np.percentile(rms, ENVELOPE_NORMALIZE_PERCENTILE))
    if peak <= ENVELOPE_SILENT_FLOOR:
        return np.array([], dtype=np.float64)

    return np.clip(rms / peak, 0.0, 1.0)


def build_head_motion(env: np.ndarray, seed: str) -> dict[str, np.ndarray] | None:
    """RMS エンベロープ -> 3軸のデルタ曲線 (deg、HOP_SECONDS 間隔)。

    env が空なら None (=頭部デルタ 0 で喋る、呼び出し元は sample_head_motion(None, t) で
    全 0 を得られる)。
    """
    n = len(env)
    if n == 0:
        return None

    # --- 頷き (pitch): 語頭・強勢の立ち上がりを検出して頷きにする ---
    fast = _one_pole_lpf(env, FAST_LPF_TAU_SECONDS)
    slow = _one_pole_lpf(env, SLOW_LPF_TAU_SECONDS)
    accent = np.maximum(fast - slow, 0.0)
    nod = _two_stage_lpf(accent, NOD_LPF_TAU_SECONDS)
    # ハードクリップだと頂点が平らに潰れて速度が折れるので、tanh で滑らかに飽和させる。
    nod = NOD_DEG * np.tanh(nod * NOD_GAIN / NOD_DEG)

    # --- 句ごとの向き (yaw/roll): 無音明けの句頭で新しい目標を引き、句中は保持する ---
    rng = random.Random(seed)
    target_yaw = np.zeros(n, dtype=np.float64)
    target_roll = np.zeros(n, dtype=np.float64)
    # その句の向きの符号 (滑らかにした yaw から sign() を取ると、方向転換の遷移中に
    # yaw が 0 を横切る瞬間に符号が反転し、頷き混入の項が跳ねてしまう。そのため
    # target_yaw と同じタイミング (句頭) だけで切り替わる、区分的に一定のこの配列を
    # 別に持たせておき、混入の符号にはこちらを使う)。
    target_side = np.ones(n, dtype=np.float64)
    silence_run = 0
    is_silent = True  # 冒頭は「無音明け」扱いにして最初の句も句頭として検出する
    side = 0.0
    current_yaw = 0.0
    current_roll = 0.0
    silence_min_hops = SILENCE_MIN_SECONDS / HOP_SECONDS
    min_interval_hops = PHRASE_MIN_INTERVAL_SECONDS / HOP_SECONDS
    last_retarget = -min_interval_hops  # 最初の句頭は必ず通す
    for i in range(n):
        if env[i] < SILENCE_ENVELOPE_THRESHOLD:
            silence_run += 1
            is_silent = silence_run >= silence_min_hops
        else:
            # 最初の句頭 (side == 0) は発話が短くても必ず通す。
            in_tail = side != 0.0 and (n - i) * HOP_SECONDS < PHRASE_MIN_TAIL_SECONDS
            if is_silent and i - last_retarget >= min_interval_hops and not in_tail:
                last_retarget = i
                if side != 0.0 and rng.random() < PHRASE_YAW_FLIP_PROBABILITY:
                    sign = -side
                else:
                    sign = side if side != 0.0 else rng.choice((-1.0, 1.0))
                current_yaw = sign * rng.uniform(PHRASE_YAW_MIN_DEG, PHRASE_YAW_MAX_DEG)
                current_roll = PHRASE_ROLL_FROM_YAW * current_yaw + rng.uniform(
                    -PHRASE_ROLL_JITTER_DEG, PHRASE_ROLL_JITTER_DEG
                )
                side = sign
            silence_run = 0
            is_silent = False
        target_yaw[i] = current_yaw
        target_roll[i] = current_roll
        target_side[i] = side if side != 0.0 else 1.0

    yaw = _two_stage_lpf(target_yaw, PHRASE_ORIENT_LPF_TAU_SECONDS)
    roll = _two_stage_lpf(target_roll, PHRASE_ORIENT_LPF_TAU_SECONDS)

    # --- 頷きへの yaw/roll 混入: 実際の頷きは純 pitch ではないので体ごと傾ける ---
    yaw = yaw + NOD_TO_YAW_MIX * nod * target_side
    roll = roll + NOD_TO_ROLL_MIX * nod * target_side

    return {
        "rotate_pitch": nod,
        "rotate_yaw": yaw,
        "rotate_roll": roll,
    }


def blink_cues(env: np.ndarray, seed: str) -> list[float]:
    """RMS エンベロープ -> 瞬目のきっかけ時刻 (発話内秒、昇順) のリスト。

    話し始め・句の切れ目 (有声のあとに SILENCE_MIN_SECONDS 以上続く無音 run の開始点)・
    文末の3種類を検出し、それぞれ確率で間引く。冒頭の無音 run (話し始め前の間) と
    発話終端まで続く末尾の無音 run は句の切れ目にしない (前者はそもそも句の後ろでは
    ない、後者は文末 cue が担当する)。

    乱数は head_motion (random.Random(seed)) と独立の系列 (":blink" サフィックス) を
    使う。build_head_motion のカーブがこの関数の追加前後で変わらないようにするため。

    env が空なら [] を返す。
    """
    n = len(env)
    if n == 0:
        return []

    rng = random.Random(f"{seed}:blink")
    duration = n * HOP_SECONDS
    silence_min_hops = SILENCE_MIN_SECONDS / HOP_SECONDS
    cues: list[float] = []

    if rng.random() < BLINK_CUE_ONSET_PROB:
        cues.append(min(BLINK_CUE_ONSET_SECONDS, duration))

    voiced_seen = False
    run_start: int | None = None
    for i in range(n):
        if env[i] < SILENCE_ENVELOPE_THRESHOLD:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None and voiced_seen and (i - run_start) >= silence_min_hops:
                if rng.random() < BLINK_CUE_PAUSE_PROB:
                    cues.append(run_start * HOP_SECONDS)
            run_start = None
            voiced_seen = True
    # ループ終了時に run_start が None でなければ、それは発話終端まで続く無音 run
    # なので句の切れ目にはしない (文末 cue に任せる)。

    if rng.random() < BLINK_CUE_END_PROB:
        end_t = max(0.0, duration - BLINK_CUE_END_LEAD_SECONDS)
        if not any(abs(end_t - c) < BLINK_CUE_MIN_GAP_SECONDS for c in cues):
            cues.append(end_t)

    cues.sort()
    return cues


def sample_head_motion(curve: dict[str, np.ndarray] | None, t: float) -> dict:
    """曲線を時刻 t (秒) で線形補間してサンプルする。

    curve=None、または空曲線の場合は全 0 を返す。範囲外の t は端の値でクランプする。
    """
    if not curve:
        return {"rotate_pitch": 0.0, "rotate_yaw": 0.0, "rotate_roll": 0.0}

    pitch_curve = curve["rotate_pitch"]
    n = len(pitch_curve)
    if n == 0:
        return {"rotate_pitch": 0.0, "rotate_yaw": 0.0, "rotate_roll": 0.0}

    index = max(0.0, t) / HOP_SECONDS
    lo = int(math.floor(index))
    if lo >= n - 1:
        return {key: float(values[-1]) for key, values in curve.items()}
    frac = index - lo
    return {key: float(values[lo] + (values[lo + 1] - values[lo]) * frac) for key, values in curve.items()}
