import argparse
import asyncio
import io
import json
import os
import random
import re
import shutil
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
import numpy as np
from pydub import AudioSegment, silence
from PIL import Image
from pydantic import BaseModel, Field
import torch

from birefnet_matting import (
    AsyncBiRefNetMatting,
    BiRefNetMatting,
    composite_frame_with_alpha,
    pack_frame_with_mask,
    whiten_background,
)
import hybrid_alpha
import input_guard
from u2netp_matting import U2NetPMatting
from modules.live_portrait.live_portrait_inferencer import LivePortraitInferencer, PendingDownload
from character_config import FaceCharacter, FaceCharacterConfigError, load_face_character, reserved_viewer_names
from modules.utils.image_helper import image_path_to_array
from modules.utils.paths import MODELS_DIR, OUTPUTS_DIR
from pose_math import (
    apply_quat_to_params,
    axis_quat,
    euler_xyz_to_quat,
    params_to_quat,
    quat_multiply,
    quat_normalize,
    quat_slerp,
    quat_to_euler_xyz,
    smoothstep,
)
from face_actions import FACE_ACTIONS, action_duration, action_params, merge_action
from config_store import (
    LIPSYNC_PARAM_LIMITS,
    LIPSYNC_PRESET_PARAM_KEYS,
    PLUTCHIK_EMOTIONS,
    PROHIBITED_TERMS_ACTION,
    PROHIBITED_TERMS_REPLY,
    SETTINGS_DIR,
    VISEME_ORDER,
    VISEME_PRESETS,
    VISEME_PRESETS_BY_EMOTION,
    VISEME_PRESETS_PATH,
    apply_tts_reading_dictionary,
    configure_emotion_tts_style,
    load_emotion_tts_style_config,
    load_prohibited_terms_dictionary,
    load_tts_reading_dictionary,
    load_tts_reading_suggestions,
    normalize_prohibited_term,
    normalize_viseme_presets,
    prohibited_terms_dictionary_payload,
    resolve_tts_reading_suggestion,
    save_prohibited_terms_dictionary,
    save_tts_reading_dictionary,
    save_viseme_presets,
    settings_source,
    tts_reading_dictionary_payload,
)
from lipsync import (
    IDLE_NORMAL_MOUTH_PARAMS,
    build_audio_only_timeline,
    build_viseme_timeline,
    extract_viseme_units_from_text,
    should_use_idle_avatar_for_viseme,
    sync_time_to_session_fps,
    timeline_item_at_time,
)
from speech_head_motion import (
    audio_envelope,
    blink_cues as compute_blink_cues,
    build_head_motion,
    sample_head_motion,
)

try:
    import face_idle_engine
except Exception as _face_idle_engine_exc:
    face_idle_engine = None
    print(f"face_idle_engine is not available, idle motion falls back to static pose: {_face_idle_engine_exc}")

try:
    import pyopenjtalk
except Exception:
    pyopenjtalk = None

# 読み正規化 (英語→カタカナ / 漢字読み解決)。手動読み辞書の後段で tts_text() から呼ぶ。
# 依存 (sudachipy/alkana/g2p_en) が無い環境でも起動できるよう防御的に import する。
try:
    from reading_normalizer import NORMALIZER_AVAILABLE, normalize_reading
except Exception as _reading_normalizer_exc:
    NORMALIZER_AVAILABLE = False

    def normalize_reading(text: str) -> str:
        return text

    print(f"reading_normalizer is not available, TTS reading normalization disabled: {_reading_normalizer_exc}")

# viewer_db: visitor level / nickname / secret-unlock management (SQLite).
# Optional - if import fails (e.g. running in a minimal env), viewer features are disabled.
try:
    import viewer_db
    # Create tables and run schema migrations (e.g. the name_registered column).
    # init_db() is the only place migrations run; without this call, UPDATEs to
    # columns added later fail with "no such column" (silently broke /name on 2026-07-11).
    viewer_db.init_db()
except Exception as _viewer_db_exc:
    viewer_db = None
    print(f"viewer_db is not available, viewer level features disabled: {_viewer_db_exc}")


IDLE_NORMAL_ROTATE_PITCH = -1.15
SPEECH_READY_ROTATE_ROLL = 0.0
# 旧: 発話開始前に 0.28 秒間、静的な ready ポーズで固まる「準備窓」の長さだった。
# 2026-07-25: 準備窓そのものを廃止し、代わりに speech_pose_params() が発話中に
# live idle ポーズ (今の顔) から ready ポーズへブレンドするようにした
# (SPEECH_POSE_BLEND_SECONDS)。0 にすることで prepare_seconds が常に 0 になり、
# render_session_frame/session_frame_pose は常に speech_pose_params 経路を通る。
# 副作用として、フロントはこの値ぶん音声再生開始を待っていたため、初音声が
# 0.28 秒早くなる。
SPEECH_READY_PREPARE_SECONDS = 0.0
# 発話開始時、生きた idle ポーズ (呼吸/姿勢シフト/頭部追従込み) から発話用の
# 規定ポーズ (speech_ready_base_pose) へブレンドするのにかける秒数。
# これが 0 だと従来通り即座に規定ポーズへスナップする (旧挙動と等価)。
SPEECH_POSE_BLEND_SECONDS = 0.35
# 発話終了後、最後の発話ポーズから idle ポーズへ戻すのにかける秒数
# (SPEECH_POSE_BLEND_SECONDS の開始側と対称、終了側のブレンド)。0 で旧挙動=即スナップ。
IDLE_RETURN_BLEND_SECONDS = 0.35
POINTER_GAZE_LIMITS = {
    "pupil_x": (-1.8, 1.8),
    "pupil_y": (-1.2, 1.2),
    "rotate_yaw": (-16.0, 16.0),
    "rotate_pitch": (-10.0, 10.0),
}
IDLE_MOTION_SETTINGS_PATH = SETTINGS_DIR / "idle_motion_settings.json"
# NOTE (2026-07-12 face_idle_engine 移行):
#   idle 動作は「サイン波直接合成」から face_idle_engine.FaceIdleEngine の
#   5レイヤー合成に置き換えた。以下の rotate_*_amplitude/period/phase,
#   pupil_y_amplitude/period/phase, pupil_look_ahead_seconds, eye_pupil_scale は
#   旧サイン波実装専用のパラメータで、エンジンはこれらを一切参照しない
#   (後方互換のため JSON キー自体は読み込み続けるが無視する)。
#   代わりに motion_scale / blink_rate_scale / gaze_scale が
#   FaceIdleEngine の全レイヤーの強さを一括調整する新パラメータ。
DEFAULT_IDLE_MOTION_SETTINGS = {
    "rotate_pitch_center": IDLE_NORMAL_ROTATE_PITCH,
    "rotate_pitch_amplitude": 0.0,
    "rotate_pitch_period": 4.8,
    "rotate_pitch_phase": 0.7,
    "rotate_yaw_center": 0.0,
    "rotate_yaw_amplitude": 3.5,
    "rotate_yaw_period": 5.6,
    "rotate_roll_amplitude": 0.4,
    "rotate_roll_period": 6.4,
    "rotate_roll_phase": 1.1,
    "pupil_y_amplitude": 0.25,
    "pupil_y_period": 3.7,
    "pupil_y_phase": 1.9,
    "pupil_look_ahead_seconds": 0.75,
    "eye_pupil_scale": 0.03,
    # --- face_idle_engine 用 (新) ---
    "motion_scale": 1.0,
    "blink_rate_scale": 1.0,
    "gaze_scale": 1.0,
    # 発話開始時の live→ready ポーズブレンド秒数 (SPEECH_POSE_BLEND_SECONDS 参照)。
    "speech_pose_blend_sec": SPEECH_POSE_BLEND_SECONDS,
    # 発話終了時の最終発話ポーズ→idle ポーズブレンド秒数 (IDLE_RETURN_BLEND_SECONDS 参照)。
    "idle_return_blend_sec": IDLE_RETURN_BLEND_SECONDS,
    # 感情基準ポーズ (EMOTION_BASE_POSE) の切替を時間ブレンドする秒数 (EmotionPoseBlender)。
    # 0 で旧挙動 (感情が変わった瞬間に基準ポーズへ即座にスナップ) と等価。
    "emotion_pose_blend_sec": 0.4,
    # 発話中の頭部モーション (speech_head_motion.build_head_motion、音声 RMS エンベロープ
    # 駆動の頷き) の振幅倍率。1.0 で計算値そのまま、0 で無効化。大きすぎ/小さすぎる場合の
    # 調整ノブ (再起動不要、PUT で即反映)。
    "speech_head_motion_scale": 1.0,
    # 発話中 (FaceIdleEngine.speaking=True) の自発瞬目 (cue/上限ギャップ由来でない)
    # の頻度倍率。1.0 未満なのは、下の speech_blink_max_gap_sec (上限ギャップ) が
    # 長い間隔を切り詰めて回数を底上げする分を相殺するため (素の1.0倍のままだと
    # 合計が多くなりすぎる)。発話中の瞬目を増やしたい/減らしたい時に一番効くのは
    # speech_blink_max_gap_sec の方 (中心値、これ自体は倍率ではなく秒数)。
    "speech_blink_rate_mult": 0.5,
    # 発話中に最後の瞬きから最長で何秒あけないか (中心値、実際は face_idle_engine の
    # SPEECH_BLINK_MAX_GAP_JITTER で ±25% ゆらぐ)。瞬目間隔は指数分布 (裾が重い) なので、
    # 自発頻度や cue 確率を上げるだけでは「長い文の途中で1回も瞬かない」を減らしきれない
    # ため、この上限ルールで裾を切る。0 以下で無効 (旧挙動)。
    "speech_blink_max_gap_sec": 4.0,
    # 発話時の規定ポーズを感情と発話ごとにずらす (speech_pose_offset 参照)。度。pitch は正が下向き。
    # ネガティブ感情は +speech_emotion_pitch_deg (下向き)、ポジティブは - (上向き)。
    "speech_emotion_pitch_deg": 2.5,
    # 発話 (セッション) ごとのゆらぎの最大幅 (±)。0 で無効。
    # 2026-09-24: 振れ幅を半分に (旧 1.0 / 2.5 / 1.5)。
    "speech_pose_jitter_pitch_deg": 0.5,
    "speech_pose_jitter_yaw_deg": 1.25,
    "speech_pose_jitter_roll_deg": 0.75,
    # 発話時の規定ポーズ (感情基準 + 上のオフセット) で上を向ける最大角 (度)。
    # 2026-09-26: joy/trust で最大 -6° まで上を向き過ぎていたため追加。頷きは下向きのみなので
    # ready ポーズにだけ掛ければ発話中の上限になる。ポインタ視線 (apply_pointer_gaze) は対象外。
    "speech_pitch_up_limit_deg": 3.0,
}
_IDLE_MOTION_SETTINGS_CACHE: tuple[float | None, dict[str, float]] | None = None
EMOTION_API_URL = os.environ.get("BRAIN_EMOTION_URL", "http://127.0.0.1:8765/api/emotion")
# packed [RGB|mask] フレームの JPEG 品質。品質/fps トレードオフの検証用に環境変数で調整可。
PACKED_JPEG_QUALITY = max(1, min(100, int(os.environ.get("PACKED_JPEG_QUALITY", "95"))))
# 0.6 は独り言の感情減衰 (brain 側の _cap_idle_emotion が既定上限0.4、
# 既に高ければさらに0.1まで絞る) と組み合わさると独り言では永遠に届かず、
# 表情が normal 固定になっていた。0.35 は減衰後の典型値 (実測 joy 0.407 /
# curiosity 0.377 程度) を拾える値 (2026-08-22、運用判断で表情の変化を増やす方向)。
EMOTION_IDLE_THRESHOLD = 0.35
_EMOTION_STATE_CACHE: tuple[float, dict[str, float]] = (0.0, {})
IDLE_EMOTION_OVERRIDE = "auto"
# 感情ごとの「静的な基準ポーズ」(中心値)。
# サイン波/ラムダによる動的成分は face_idle_engine.FaceIdleEngine の5レイヤー合成に
# 置き換えたため、ここに残るのはエンジン出力へ加算するだけの定数値のみ。
_BASE_POSE_KEYS = ("rotate_pitch", "rotate_yaw", "rotate_roll", "eyebrow", "blink", "pupil_x", "pupil_y", "smile")


def _base_pose(**overrides) -> dict:
    pose = {key: 0.0 for key in _BASE_POSE_KEYS}
    pose.update(overrides)
    return pose


EMOTION_BASE_POSE = {
    "normal": _base_pose(rotate_pitch=IDLE_NORMAL_ROTATE_PITCH),
    "joy": _base_pose(rotate_pitch=-2.0),
    # 2026-08-25 運用判断: sadness は旧 anticipation のポーズを流用
    # (旧値: rotate_pitch=2.0, blink=-4.0, eyebrow=-15.0)。
    "sadness": _base_pose(rotate_pitch=0.0, blink=-3.0, eyebrow=-2.0, pupil_x=-5.0),
    "anger": _base_pose(rotate_pitch=-2.0, eyebrow=-25.0),
    "disgust": _base_pose(rotate_pitch=-1.0, blink=-1.5, eyebrow=-15.0, pupil_x=5.0, pupil_y=-5.0),
    "surprise": _base_pose(rotate_pitch=-2.5, pupil_y=5.0),
    "fear": _base_pose(rotate_pitch=-2.0, blink=-4.0, smile=-0.33),
    "trust": _base_pose(rotate_pitch=-3.0, rotate_roll=-2.0),
    # 2026-08-25 運用判断: anticipation は意図的に normal と同一ポーズ
    # (旧値: blink=-3.0, eyebrow=-2.0, pupil_x=-5.0 は sadness へ移動)。
    "anticipation": _base_pose(rotate_pitch=IDLE_NORMAL_ROTATE_PITCH),
}
# 後方互換エイリアス: 感情ラベルの列挙 (Plutchik 8種、"normal" を含まない) に使う。
# 値の中身は EMOTION_BASE_POSE と同じ静的 dict (旧 lambda ベースの EMOTION_IDLE_PROFILES とは異なるが、
# キー集合はテスト/エンドポイントの列挙用途を満たす)。
EMOTION_IDLE_PROFILES = {key: value for key, value in EMOTION_BASE_POSE.items() if key != "normal"}
IDLE_EMOTION_MODES = {"auto", "idle_normal", *[f"idle_{emotion}" for emotion in EMOTION_IDLE_PROFILES]}
ZERO_ENGINE_MOTION = {
    "rotate_pitch": 0.0,
    "rotate_yaw": 0.0,
    "rotate_roll": 0.0,
    "pupil_x": 0.0,
    "pupil_y": 0.0,
    "blink": 0.0,
    "eyebrow_delta": 0.0,
    "smile_delta": 0.0,
}


def apply_final_pose_clamp(params: dict) -> dict:
    """合成後の最終ポーズを一元的にクランプする (face_idle_engine.clamp_final_pose の薄いラッパ)。

    face_idle_engine が読み込めない環境でも呼び出し元を壊さないよう、
    その場合はクランプなしでそのまま返す。
    """
    if face_idle_engine is None:
        return params
    return face_idle_engine.clamp_final_pose(params)


def load_idle_motion_settings() -> dict[str, float]:
    global _IDLE_MOTION_SETTINGS_CACHE
    source = settings_source(IDLE_MOTION_SETTINGS_PATH)
    mtime = source.stat().st_mtime if source.exists() else None
    if _IDLE_MOTION_SETTINGS_CACHE and _IDLE_MOTION_SETTINGS_CACHE[0] == mtime:
        return _IDLE_MOTION_SETTINGS_CACHE[1]

    settings = dict(DEFAULT_IDLE_MOTION_SETTINGS)
    if source.exists():
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                for key, default_value in DEFAULT_IDLE_MOTION_SETTINGS.items():
                    value = raw.get(key, default_value)
                    if isinstance(value, (int, float)):
                        settings[key] = float(value)
        except Exception as exc:
            print(f"Failed to load idle motion settings from {source}: {exc}")
    else:
        save_idle_motion_settings(settings)
        mtime = IDLE_MOTION_SETTINGS_PATH.stat().st_mtime if IDLE_MOTION_SETTINGS_PATH.exists() else None

    _IDLE_MOTION_SETTINGS_CACHE = (mtime, settings)
    return settings


def save_idle_motion_settings(settings: dict[str, float]) -> dict[str, float]:
    normalized = dict(DEFAULT_IDLE_MOTION_SETTINGS)
    for key, default_value in DEFAULT_IDLE_MOTION_SETTINGS.items():
        value = settings.get(key, default_value)
        if isinstance(value, (int, float)):
            normalized[key] = float(value)
    IDLE_MOTION_SETTINGS_PATH.write_text(json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8")
    global _IDLE_MOTION_SETTINGS_CACHE
    _IDLE_MOTION_SETTINGS_CACHE = (
        IDLE_MOTION_SETTINGS_PATH.stat().st_mtime if IDLE_MOTION_SETTINGS_PATH.exists() else None,
        normalized,
    )
    return normalized


def current_emotion_scores() -> dict[str, float]:
    global _EMOTION_STATE_CACHE
    now = time.perf_counter()
    cached_at, cached_scores = _EMOTION_STATE_CACHE
    if now - cached_at < 0.35:
        return dict(cached_scores)

    try:
        with urllib.request.urlopen(EMOTION_API_URL, timeout=0.05) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        _EMOTION_STATE_CACHE = (now, {})
        return {}

    raw_scores = payload.get("discrete") or payload.get("discrete_emotions") or {}
    if not isinstance(raw_scores, dict) or not any(float(v or 0.0) > 0.001 for v in raw_scores.values()):
        raw_scores = {}
        primary = payload.get("primary")
        if primary:
            raw_scores[str(primary)] = payload.get("intensity", 0.0)
        secondary = payload.get("secondary")
        if secondary:
            raw_scores[str(secondary)] = payload.get("secondary_intensity", 0.0)

    # 2026-08-22: brain の discrete (および上のフォールバックで primary/secondary
    # から組み立てた raw_scores) は9ラベル体系 (curiosity/anger_serious/embarrassment
    # を含む) で、Plutchik 8種のキーしか見ない旧実装 (raw_scores.get(emotion, 0.0)) だと
    # curiosity 等が黙って 0.0 扱いになっていた。独り言の感情の93%は curiosity なので、
    # active_idle_emotion() 以下の全消費者 (base_pose/motion profiles/eye micro/
    # lipsync dynamic range) にとって表情が常に normal に落ちる原因になっていた。
    # normalize_plutchik_emotion_scores() で変換してから拾う。
    plutchik_scores = normalize_plutchik_emotion_scores(raw_scores)
    scores = {emotion: plutchik_scores.get(emotion, 0.0) for emotion in EMOTION_IDLE_PROFILES}
    _EMOTION_STATE_CACHE = (now, scores)
    return dict(scores)


def active_idle_emotion(mode: str | None = None) -> tuple[str, float] | None:
    effective_mode = IDLE_EMOTION_OVERRIDE if mode is None else mode
    if effective_mode == "idle_normal":
        return None
    if effective_mode.startswith("idle_"):
        emotion = effective_mode.removeprefix("idle_")
        if emotion in EMOTION_IDLE_PROFILES:
            return emotion, 1.0

    scores = current_emotion_scores()
    if not scores:
        return None
    emotion, score = max(scores.items(), key=lambda item: item[1])
    if score < EMOTION_IDLE_THRESHOLD:
        return None
    return emotion, score


def valid_idle_emotion_mode(mode: str | None) -> str:
    if mode in IDLE_EMOTION_MODES:
        return mode
    return IDLE_EMOTION_OVERRIDE


def base_pose_for_idle_emotion(idle_emotion_mode: str | None = None) -> dict:
    """現在アクティブな感情 (または idle_emotion_mode 指定) の静的基準ポーズを返す。"""
    active = active_idle_emotion(idle_emotion_mode)
    if active is None:
        return EMOTION_BASE_POSE["normal"]
    emotion, _score = active
    return EMOTION_BASE_POSE.get(emotion, EMOTION_BASE_POSE["normal"])


def emotion_idle_blink_baseline(idle_emotion_mode: str | None = None) -> float:
    return float(base_pose_for_idle_emotion(idle_emotion_mode).get("blink", 0.0))


class EmotionPoseBlender:
    """感情基準ポーズ (EMOTION_BASE_POSE) の切替を時間ブレンドする。

    発話で感情が切り替わると、何も
    しないと直前の idle フレームと発話1フレーム目の間で基準ポーズの差が1フレームで
    跳ぶ (特に pupil_x はエンジンのブレンド対象外のため目立つ)。ChatbotPortraitServer が
    1個だけ保持し (blended_base_pose() 経由)、描画/公開系の各経路が毎フレーム tick() を
    呼ぶことで、感情切替そのものを滑らかにする。テストでは now_fn を注入して壁時計に
    依存せず決定論的に検証する。
    """

    def __init__(self, now_fn=time.perf_counter):
        self._now_fn = now_fn
        self._current_key: str | None = None
        self._from_pose: dict | None = None
        self._blend_start: float | None = None
        self._last_pose: dict | None = None

    def tick(self, active: tuple[str, float] | None, blend_sec: float) -> dict:
        key = active[0] if active else "normal"
        target = EMOTION_BASE_POSE.get(key, EMOTION_BASE_POSE["normal"])
        now = self._now_fn()

        if self._current_key is None:
            # 初回呼び出し: まだ「今の顔」が無いので target へブレンドなしで合わせる
            # (存在しない from ポーズから補間すると起動直後に不定な動きになる)。
            self._current_key = key
            result = dict(target)
            self._last_pose = result
            return dict(result)

        if key != self._current_key:
            # 感情切替: from は「直近に実際に返したポーズ」にする (ブレンド中かどうか
            # に関わらず)。ブレンド途中の割り込みでも現在値から継続でき、旧ターゲットへ
            # 一旦スナップすることがない。
            self._from_pose = dict(self._last_pose)
            self._blend_start = now
            self._current_key = key

        if self._from_pose is None:
            # ブレンド未実行のままキーが据え置かれている: 既に target と一致している。
            result = dict(target)
        else:
            elapsed = now - self._blend_start
            alpha = 1.0 if blend_sec <= 0 else smoothstep(elapsed / blend_sec)
            if alpha >= 1.0:
                result = dict(target)
                self._from_pose = None
                self._blend_start = None
            else:
                result = {
                    pose_key: self._from_pose[pose_key]
                    + (target[pose_key] - self._from_pose[pose_key]) * alpha
                    for pose_key in _BASE_POSE_KEYS
                }

        self._last_pose = result
        return dict(result)


def blended_base_pose(server: Any, idle_emotion_mode: str | None = None) -> dict:
    """感情基準ポーズをブレンド込みで返す (EmotionPoseBlender を1tick進めるヘルパー)。

    active_idle_emotion などと同じくモジュール関数にして、server を明示的な
    引数に取る (ChatbotPortraitServer のメソッドにしない): render_session_frame 等は
    ChatbotPortraitServer.__init__ を経由しない軽量テストスタブに types.MethodType で
    束縛されることがあり (tests/test_speech_pose_blend.py の _FakeRenderServer 等)、
    self.blended_base_pose(...) という属性参照にするとそのスタブでは AttributeError に
    なってしまう。server.emotion_pose_blender が無い場合は従来通りブレンドなしの
    静的ポーズを返す (=base_pose=None を渡すのと等価、既存テストの決定論を壊さない)。
    """
    blender = getattr(server, "emotion_pose_blender", None)
    if blender is None:
        return base_pose_for_idle_emotion(idle_emotion_mode)
    blend_sec = float(load_idle_motion_settings().get("emotion_pose_blend_sec", 0.4))
    return blender.tick(active_idle_emotion(idle_emotion_mode), blend_sec)


def current_action_params(server: Any, session: Any = None, speech_t: float = 0.0) -> dict:
    """いま顔に重ねる action (face_actions) の上書きパラメータ。

    action はリップシンクと重ねず、発話が終わってから再生する。action の時計は
    「発話終了からの経過秒」: 発話フレームを描くたびに (speech_t - 音声長) を壁時計と一緒に
    server.last_action に覚え、以後はどの描画経路もそこから壁時計で進めて引く。発話中は負
    (= {})、フロントが idle フレームに切り替えた時点から action が走る。
    session に action 無しの発話フレームを渡すと打ち切る (次の発話のリップシンクと重ねない)。
    session=None (idle 経路) は読むだけ。blended_base_pose と同じ理由で server を明示的な
    引数に取る (types.MethodType で束縛するテストスタブ対策)。
    """
    now = time.monotonic()
    if session is not None:
        server.last_speech_frame_at = now  # POST /face/action が発話中かを見る
        if session.action:
            server.last_action = (session.action, speech_t - session.duration_ms / 1000.0, now)
        else:
            server.last_action = None
    last = getattr(server, "last_action", None)
    if last is None:
        return {}
    name, t, at = last
    t += now - at
    params = action_params(name, t)
    if not params and t > 0:
        server.last_action = None
    return params


def action_remaining_seconds(server: Any) -> float:
    """再生待ち/再生中の action が終わるまでの残り秒数 (無ければ 0)。読むだけで状態は変えない。

    発話中 (経過秒が負) は「残りの発話 + action 全体」になる。
    """
    last = getattr(server, "last_action", None)
    if last is None or last[0] not in FACE_ACTIONS:
        return 0.0
    name, t, at = last
    return max(0.0, action_duration(name) - (t + time.monotonic() - at))


POINTER_GAZE_WEIGHTS = {
    "pupil_x": 1.0,
    "pupil_y": 0.6,
    "rotate_yaw": 12.0,
    "rotate_pitch": 6.0,
}
POINTER_GAZE_UP_PITCH_WEIGHT = 8.0
FACE_REACT_AUDIO_ONLY_DEBUG = False
# 参照ゼロの死蔵 2026-08-26 コメント化、安定後に削除 (compress_long_silences 専用フラグ)
# TTS_COMPRESS_SILENCE = False
# TTS_MIN_SILENCE_MS = 180
# TTS_KEEP_HEAD_SILENCE_MS = 80
# TTS_KEEP_MID_SILENCE_MS = 90
# TTS_KEEP_TAIL_SILENCE_MS = 120


LOG_PATH = Path(os.environ.get("FACE_REACT_LOG_PATH", str(Path(__file__).with_name("face_react_api.log"))))
# Face images loaded from the browser ("Load Face Image") are saved here (outputs/ is git-ignored).
AVATAR_UPLOAD_DIR = Path(__file__).resolve().parent / "outputs" / "avatar"
AVATAR_UPLOAD_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
AVATAR_UPLOAD_MAX_BYTES = 30 * 1024 * 1024
# The last loaded face, reused at startup. It is tied to character.yaml's image (path and
# modification time), so pointing `image` elsewhere, starting another character, or saving a
# new picture over that file goes back to the yaml's face. characters/face.png (face.jpg) comes
# before both at startup (startup_face_image).
AVATAR_CURRENT_PATH = SETTINGS_DIR / "loaded_face.json"
# BiRefNet on/off as last chosen in the settings page. Until a choice is saved, BIREFNET_ENABLED decides.
BIREFNET_CHOICE_PATH = SETTINGS_DIR / "birefnet.json"
# "lip 画像を使う": while speaking, animate the image loaded with "Load Lip Image", or else
# characters/lip.png (lip.jpg), instead of the face image.
LIP_IMAGE_DIR = SETTINGS_DIR
LIP_IMAGE_CHOICE_PATH = SETTINGS_DIR / "lip_image.json"
LIP_CURRENT_PATH = SETTINGS_DIR / "loaded_lip.json"


def _png_or_jpg(folder: Path, stem: str) -> Path:
    png, jpg = folder / f"{stem}.png", folder / f"{stem}.jpg"
    return jpg if jpg.is_file() and not png.is_file() else png


def default_lip_image(folder: Path = LIP_IMAGE_DIR) -> Path:
    """characters/lip.png, or lip.jpg if there is no lip.png. The file may not exist."""
    return _png_or_jpg(folder, "lip")


def startup_face_image(character_yaml: Path, folder: Path = SETTINGS_DIR) -> Path | None:
    """characters/face.png (face.jpg), shown at every start instead of character.yaml's image.

    Only for the character.yaml next to the characters folder: one started with -Character has its own picture.
    """
    face = _png_or_jpg(folder, "face")
    return face if face.is_file() and Path(character_yaml).resolve().parent == folder.parent else None


def lip_image_on_at_start(avatar_path: str, folder: Path = LIP_IMAGE_DIR, choice_path: Path | None = None) -> bool:
    """The saved on/off. Until one is saved: on when characters has both the face shown and a lip image."""
    choice = saved_birefnet_choice(choice_path or LIP_IMAGE_CHOICE_PATH)
    if choice is None:
        return Path(avatar_path).parent == folder and default_lip_image(folder).is_file()
    return choice


def find_lip_image(folder: Path = LIP_IMAGE_DIR, pointer: Path = LIP_CURRENT_PATH) -> Path | None:
    # Like the face image: saving a new characters/lip.png goes back from the loaded image to that file.
    default = default_lip_image(folder)
    loaded = saved_avatar_for(default, pointer)
    if loaded:
        return Path(loaded)
    return default if default.is_file() else None


def saved_birefnet_choice(path: Path = BIREFNET_CHOICE_PATH) -> bool | None:
    try:
        enabled = json.loads(path.read_text(encoding="utf-8")).get("enabled")
    except (OSError, ValueError, AttributeError):
        return None
    return enabled if isinstance(enabled, bool) else None


def _mtime_ns(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def saved_avatar_for(character_image: Path, pointer: Path = AVATAR_CURRENT_PATH) -> str | None:
    try:
        data = json.loads(pointer.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("character_image") != str(character_image):
        return None
    if data.get("character_mtime_ns") != _mtime_ns(character_image):
        return None
    path = data.get("path")
    return path if isinstance(path, str) and Path(path).is_file() else None


def remember_avatar(character_image: Path, path: str, pointer: Path = AVATAR_CURRENT_PATH) -> None:
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(
        json.dumps(
            {"character_image": str(character_image), "character_mtime_ns": _mtime_ns(character_image), "path": path},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


EMOJI_RE = re.compile(
    "["
    "\U0001F1E6-\U0001F1FF"
    "\U0001F300-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U00002600-\U000026FF"
    "\U00002B00-\U00002BFF"
    "\U00002300-\U000023FF"
    "\ufe0e\ufe0f\u200d\u20e3"
    "]+"
)
# TTS 向けポーズ変換: 三点リーダ (…/‥/ピリオド3個以上) の連なり。
# 絵文字と合わせて「。」に変換すると TTS が自然な間 (ポーズ) として読む。
ELLIPSIS_RUN_RE = re.compile(r"(?:[…‥]+|\.{3,})")
# 「。」変換後の後始末: 連続句点の圧縮、他の文末記号・読点の直後に生じた余分な句点の除去。
PAUSE_DUP_RE = re.compile(r"。{2,}")
PAUSE_AFTER_PUNCT_RE = re.compile(r"([!?！？])。")
PAUSE_AFTER_COMMA_RE = re.compile(r"、。")
LAUGHTER_RE = re.compile(r"[\(（]\s*(?:笑|笑い|わら|w|ｗ)+\s*[\)）]")
PAREN_MARKUP_RE = re.compile(r"[\(（][^()\r\n（）]{0,40}[\)）]")
TAIL_SPEECH_MARKUP_RE = re.compile(
    r"(?:\s*(?:[\(（]\s*(?:笑|小声)\s*[\)）]|[!！][?？]?\s*笑))+\s*$"
)
KAOMOJI_RE = re.compile(
    r"[\(（][^()\r\n]{0,40}"
    r"[\u00b4`\u02cb\u2032\u2035\u25bd\u25c7\u2200\u03c9\u30fb\u30fc\uff65\uff3e_*>＜＞><\u266a\u2606\u2605]"
    r"[^()\r\n]{0,40}[\)）]"
)


def remove_emoji(text: str | None) -> str | None:
    if text is None:
        return None
    return EMOJI_RE.sub("", text)


def clean_speech_markup(text: str | None, *, to_pause: bool = True) -> str | None:
    """発話マークアップ (絵文字・顔文字・(笑) 等) を除去する。

    to_pause=True (既定、TTS向け): 絵文字と三点リーダを削除ではなく「。」に変換し、
    TTS が自然な間 (ポーズ) として読むようにする。変換で生じた余分な句点
    (「。。」「!。」「、。」) は後始末で圧縮する。
    to_pause=False: 従来どおり削除のみ (呼び名など、句点を混ぜたくない用途)。
    """
    if text is None:
        return None
    if to_pause:
        cleaned = ELLIPSIS_RUN_RE.sub("。", text)
        cleaned = EMOJI_RE.sub("。", cleaned)
    else:
        cleaned = ELLIPSIS_RUN_RE.sub("", text)
        cleaned = remove_emoji(cleaned) or ""
    cleaned = LAUGHTER_RE.sub("", cleaned)
    cleaned = KAOMOJI_RE.sub("", cleaned)
    cleaned = PAREN_MARKUP_RE.sub("", cleaned)
    cleaned = TAIL_SPEECH_MARKUP_RE.sub("", cleaned)
    if to_pause:
        cleaned = PAUSE_DUP_RE.sub("。", cleaned)
        cleaned = PAUSE_AFTER_PUNCT_RE.sub(r"\1", cleaned)
        cleaned = PAUSE_AFTER_COMMA_RE.sub("。", cleaned)
        cleaned = cleaned.lstrip("。")
    return cleaned


def speech_text(text: str, *, to_pause: bool = True) -> str:
    cleaned = clean_speech_markup(text, to_pause=to_pause) or ""
    cleaned = cleaned.replace("\r", "").replace("\n", "")
    return cleaned.strip()


def find_prohibited_term(text: str | None) -> str | None:
    if not text:
        return None

    candidates = [
        normalize_prohibited_term(text),
        normalize_prohibited_term(clean_speech_markup(text) or ""),
        normalize_prohibited_term(speech_text(text)),
    ]
    for term in load_prohibited_terms_dictionary():
        normalized_term = normalize_prohibited_term(term)
        if not normalized_term:
            continue
        if any(normalized_term in candidate for candidate in candidates):
            return term
    return None


# =============================================================
# 視聴者レベルシステム (viewer_db 連携)
# すべて LLM を通さずコードで決定論的に処理する。
# =============================================================

# /name コマンドのパターン。「/name あいうえお」「／name あいうえお」など。
_NAME_COMMAND_RE = re.compile(r"^\s*[/\uff0f]name\s+(.+)$", re.IGNORECASE)


# /name で登録させない呼び名。キャラクター自身の名前を誰でも名乗れてしまうと、
# なりすましができてしまう。create_app() が character.yaml のキャラ名で設定する。
# 環境変数 RESERVED_VIEWER_NAMES にカンマ区切りで追加できる。
_CHARACTER_NAME = ""
_DEFAULT_RESERVED_VIEWER_NAMES: tuple[str, ...] = ()


def set_character_for_viewer_names(character: FaceCharacter) -> None:
    """Derive the reserved viewer names from the character (called once from create_app)."""
    global _CHARACTER_NAME, _DEFAULT_RESERVED_VIEWER_NAMES
    _CHARACTER_NAME = character.name
    _DEFAULT_RESERVED_VIEWER_NAMES = reserved_viewer_names(character)


def _normalize_viewer_name(name: str) -> str:
    """予約語判定用の正規化。全角/半角・大文字小文字・ひらがな/カタカナを吸収する。"""
    folded = unicodedata.normalize("NFKC", name).strip().casefold()
    # ひらがな -> カタカナ (「ながと」も弾く)
    return "".join(
        chr(ord(ch) + 0x60) if "ぁ" <= ch <= "ゖ" else ch
        for ch in folded
    )


def _reserved_viewer_names() -> set[str]:
    extra = os.environ.get("RESERVED_VIEWER_NAMES", "")
    names = list(_DEFAULT_RESERVED_VIEWER_NAMES) + [n for n in extra.split(",") if n.strip()]
    return {_normalize_viewer_name(n) for n in names if n.strip()}


def is_reserved_viewer_name(name: str | None) -> bool:
    """/name で登録を拒否すべき呼び名か。"""
    if not name:
        return False
    return _normalize_viewer_name(name) in _reserved_viewer_names()


# 呼び名の文字数上限。質問文を誤って /name 付きで送ると、その文章がそのまま
# 呼び名になってしまう (2026-10-31「/hair以外のコマンドはある？」が登録された実例)。
MAX_VIEWER_NAME_LEN = 15


def name_rejected_reply(name: str) -> str | None:
    """/name を拒否すべきならキャラクターの固定応答 (LLM を通さない) を返す。登録してよければ None。"""
    if is_reserved_viewer_name(name):
        who = _CHARACTER_NAME or "わたし"
        return f"ごめんね、「{name}」は{who}にとって特別な名前だから、他の呼び名にしてほしいな〜"
    if len(name) > MAX_VIEWER_NAME_LEN:
        return f"ごめんね、呼び名は{MAX_VIEWER_NAME_LEN}文字までにしてほしいな〜"
    return None


def parse_name_command(text: str | None) -> str | None:
    """/name コマンドなら呼び名を返す。そうでなければ None。"""
    if not text:
        return None
    match = _NAME_COMMAND_RE.match(text.strip())
    if not match:
        return None
    name = match.group(1).strip()
    # 絵文字・マークアップを除去してから使う (呼び名に句点を混ぜないため to_pause=False)
    name = speech_text(name, to_pause=False) or name.strip()
    name = name[:32].strip()
    return name or None


def viewer_display_name(viewer: dict | None, fallback: str) -> str:
    """視聴者の呼び名を返す。未登録なら fallback。"""
    if viewer and viewer.get("display_name"):
        return str(viewer["display_name"])
    return fallback


def name_registered_reply(name: str) -> str:
    """/name 登録時の固定応答 (LLMを通さない)。"""
    return f"{name}さんだね、覚えたよ～♪　これからよろしくね！"


def level_up_suffix(old_level: int, new_level: int, name: str, viewer: dict | None = None) -> str:
    """レベルアップ時に応答末尾に添える一言 (LLMを通さない)。

    viewer (comment_count / first_seen) から「まだ来たばかり」と判断できる場合は
    「いつも」を避け、「来てくれてありがとう」に差し替える。
    条件: first_seen (unix秒) から3日 (259200秒) 未満、または comment_count が30以下。
    viewer=None (呼び出し元が視聴者を特定できない場合) は従来文のまま (後方互換)。
    """
    if viewer is not None:
        comment_count = viewer.get("comment_count")
        first_seen = viewer.get("first_seen")
        is_newcomer = isinstance(comment_count, (int, float)) and comment_count <= 30
        if not is_newcomer and isinstance(first_seen, (int, float)):
            is_newcomer = (time.time() - first_seen) < 259200
        if is_newcomer:
            return f" あ、{name}さんレベル{new_level}になったね！来てくれてありがとう〜"
    return f" あ、{name}さんレベル{new_level}になったね！いつもありがとう〜"


def append_log(message: str) -> None:
    try:
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        with LOG_PATH.open("a", encoding="utf-8") as log_file:
            log_file.write(f"[{timestamp}] {message}\n")
    except Exception:
        pass


def read_http_error_body(exc: urllib.error.HTTPError) -> str:
    try:
        return exc.read().decode("utf-8", errors="replace")
    except Exception:
        return ""


def compact_error_body(body: str, limit: int = 800) -> str:
    cleaned = " ".join((body or "").split())
    if len(cleaned) > limit:
        return f"{cleaned[:limit]}..."
    return cleaned


def tts_text_for_split(text: str) -> str:
    """読み正規化まで済ませ、空白だけを落としたテキストを返す。

    チャンク分割の文字数カウントを TTS に実際に渡る文字数と一致させるために使う。
    「。」は split_tts_text の区切りに要るのでここでは残し、tts_text() 側で落とす。
    """
    cleaned = apply_tts_reading_dictionary(speech_text(text))
    if TTS_READING_NORMALIZER_ENABLED and NORMALIZER_AVAILABLE:
        cleaned = normalize_reading(cleaned)
    kept = []
    for char in cleaned:
        category = unicodedata.category(char)
        if char.isspace() or category[0] == "Z":
            continue
        kept.append(char)
    return "".join(kept)


def tts_text(text: str) -> str:
    return tts_text_for_split(text).replace("。", "")


# 読み正規化の有効/無効 (TTS_READING_NORMALIZER=0 で無効化。既定は有効)。
TTS_READING_NORMALIZER_ENABLED = os.environ.get("TTS_READING_NORMALIZER", "1").strip().lower() not in ("0", "false", "no", "off")

# brain の感情ラベル体系 (RESPONSE_SCHEMA) のうち Plutchik 8種に無いものの対応表。
# embarrassment / neutral は対応先が無いため未登録 → None (デフォルトプリセット)。
BRAIN_EMOTION_TO_PLUTCHIK = {
    "anger_serious": "anger",
    "curiosity": "anticipation",
}


def normalize_plutchik_emotion(label: Any) -> str | None:
    """感情ラベルを Plutchik 8種に正規化する。該当なしは None。"""
    if not isinstance(label, str):
        return None
    label = BRAIN_EMOTION_TO_PLUTCHIK.get(label, label)
    return label if label in PLUTCHIK_EMOTIONS else None


def normalize_plutchik_emotion_scores(raw_scores: dict[str, Any]) -> dict[str, float]:
    """brain の生ラベル (9ラベル体系) のスコア辞書を Plutchik 8種のスコア辞書に正規化する。

    current_emotion_scores() が /api/emotion の "discrete" (またはそのフォールバックの
    primary/secondary) から組み立てた辞書を渡す想定。キーごとに normalize_plutchik_emotion()
    (=既存の BRAIN_EMOTION_TO_PLUTCHIK 変換表) を通し、変換できないラベル
    (embarrassment/neutral 等) は捨てる。HTTP に依存しない純関数なのでテストしやすい。

    複数の生ラベルが同じ Plutchik ラベルに収束する場合 (例: "anger" と "anger_serious"
    はどちらも "anger" になる。curiosity->anticipation は他の生ラベルと衝突しない) は、
    合算ではなく max を採用する。anger と anger_serious は独立した別々の感情ではなく
    同じ「怒り」の強度違いの2軸 (brain の discrete_emotions は両方を同時に
    保持しうる) なので、足し合わせると同一信号を二重計上して閾値判定
    (EMOTION_IDLE_THRESHOLD) を実際より過大評価してしまう。max なら「強い方の読み」を
    代表値として使うだけで済む。
    """
    normalized: dict[str, float] = {}
    if not isinstance(raw_scores, dict):
        return normalized
    for label, raw_value in raw_scores.items():
        plutchik_label = normalize_plutchik_emotion(label)
        if plutchik_label is None:
            continue
        try:
            score = max(0.0, min(1.0, float(raw_value or 0.0)))
        except (TypeError, ValueError):
            continue
        existing = normalized.get(plutchik_label)
        normalized[plutchik_label] = score if existing is None else max(existing, score)
    return normalized


def resolve_request_emotion(request_emotion: str | None, last_brain_emotion: dict | None) -> str | None:
    """発話に使う口形プリセットの感情ラベルを解決する。

    1. request_emotion が Plutchik に正規化できればそれを優先。
    2. なければ last_brain_emotion (brain 由来) の display_emotion を優先し、
       無ければ従来の emotion を使う (display_emotion 不在時は完全に従来動作)。
       /api/chat 経由では dict ({primary, intensity, ...})、旧経路では文字列の両形式がある。
    3. どちらも無ければ None (config_store 側でデフォルトプリセットにフォールバック)。
    """
    resolved = normalize_plutchik_emotion(request_emotion)
    if resolved:
        return resolved
    if isinstance(last_brain_emotion, dict):
        emotion = last_brain_emotion.get("display_emotion") or last_brain_emotion.get("emotion")
        if isinstance(emotion, dict):
            emotion = emotion.get("primary")
        return normalize_plutchik_emotion(emotion)
    return None


def emotion_tts_params(emotion_payload: dict | None, *, style: bool = True) -> dict[str, Any]:
    """brain の emotion/mode を TTS の style/style_weight に変換する。

    設定は character.yaml の voice (model / style_map) で、起動時に
    config_store.configure_emotion_tts_style() が設定する。enabled=false のとき {}。
    enabled=true のときは、感情が Neutral 相当の発話でも model_name は常に返し、
    全発話の声を同じモデルに揃える (style=False で model_name のみ)。
    """
    style_config = load_emotion_tts_style_config()
    if not style_config.get("enabled"):
        return {}
    params: dict[str, Any] = {}
    model_name = style_config.get("model_name")
    if isinstance(model_name, str) and model_name.strip():
        params["model_name"] = model_name.strip()
        params["speaker_id"] = int(style_config.get("speaker_id") or 0)
    if not style or not isinstance(emotion_payload, dict):
        return params
    # display_emotion (生成テキストから再推定した表示用感情) を優先し、
    # 無ければ従来の emotion (入力コメント由来) にフォールバックする。
    emotion = emotion_payload.get("display_emotion") or emotion_payload.get("emotion")
    intensity = 0.5
    primary: str | None = None
    if isinstance(emotion, dict):
        raw = emotion.get("primary")
        primary = raw if isinstance(raw, str) else None
        try:
            intensity = float(emotion.get("intensity", 0.5))
        except (TypeError, ValueError):
            intensity = 0.5
    elif isinstance(emotion, str):
        primary = emotion
    style_map = style_config.get("style_map") or {}
    style = None
    normalized = normalize_plutchik_emotion(primary) if primary else None
    if normalized:
        style = style_map.get(normalized)
    weight_scale = 1.0
    mode = emotion_payload.get("mode")
    mode_override = style_config.get("mode_override") or {}
    if isinstance(mode, str):
        override = mode_override.get(mode)
        if isinstance(override, dict) and override.get("style"):
            style = str(override["style"])
            try:
                weight_scale = float(override.get("weight_scale", 1.0))
            except (TypeError, ValueError):
                weight_scale = 1.0
    if not style or not isinstance(style, str):
        return params
    weight_config = style_config.get("weight") or {}

    def _weight_value(key: str, default: float) -> float:
        try:
            return float(weight_config.get(key, default))
        except (TypeError, ValueError):
            return default

    intensity = max(0.0, min(1.0, intensity))
    style_weight = round(
        min(
            _weight_value("max", 2.0),
            (_weight_value("base", 0.6) + _weight_value("per_intensity", 0.9) * intensity)
            * weight_scale,
        ),
        2,
    )
    params["style"] = style
    params["style_weight"] = style_weight
    return params


# 単体で音になる文字 (ひらがな・カタカナ・漢字・英数字・ギリシャ文字)。
# 長音記号「ー」や中黒・繰り返し記号は直前の音が無いと発音できないので含めない。
PRONOUNCEABLE_PATTERN = re.compile(
    r"[ぁ-ゖァ-ヺ一-鿿㐀-䶿々"
    r"0-9A-Za-z０-９Ａ-Ｚａ-ｚͰ-Ͽἀ-῿]"
)


def has_pronounceable_text(text: str) -> bool:
    """TTS に投げる価値がある文字を含むか。

    「〜」「ー」「!?」等の記号だけのチャンクは Style-Bert-VITS2 で
    ダッシュ音素 (`-`) 1個に潰れ、意味のない大音量ノイズが鳴る。
    """
    return bool(PRONOUNCEABLE_PATTERN.search(text))


def split_evenly(text: str, max_chars: int) -> list[str]:
    """句読点が無い長い文を max_chars 以下の断片に均等分割する。

    先頭から max_chars ずつ切ると端数が 1〜2 文字になることがあり、その断片だけを
    TTS に投げると読みが不安定になる (「〜」1文字はダッシュ音素のノイズになる)。
    先に個数を決めてから割ることで、どの断片も同程度の長さを保つ。
    """
    if not text:
        return []
    count = -(-len(text) // max_chars)
    size = -(-len(text) // count)
    return [text[index:index + size] for index in range(0, len(text), size)]


def split_tts_text(text: str, max_chars: int = 22) -> list[str]:
    parts = re.split(r"([。！？!?、,])", text)
    chunks: list[str] = []
    current = ""
    for index in range(0, len(parts), 2):
        part = parts[index]
        punct = parts[index + 1] if index + 1 < len(parts) else ""
        unit = f"{part}{punct}".strip()
        if not unit:
            continue
        if current and len(current) + len(unit) > max_chars:
            chunks.append(current)
            current = unit
        else:
            current += unit
        if punct == "。":
            chunks.append(current)
            current = ""
            continue
        if len(current) > max_chars:
            pieces = split_evenly(current, max_chars)
            chunks.extend(pieces[:-1])
            current = pieces[-1]
    if current:
        chunks.append(current)
    return chunks or [text]


class ExpressionRequest(BaseModel):
    rotate_pitch: float = 0
    rotate_yaw: float = 0
    rotate_roll: float = 0
    blink: float = 0
    eyebrow: float = 0
    wink: float = 0
    pupil_x: float = 0
    pupil_y: float = 0
    aaa: float = 0
    eee: float = 0
    woo: float = 0
    smile: float = 0
    yp3_X: float = 0
    yp7_X: float = 0
    yp7_Y: float = 0
    yp14_X: float = 0
    yp14_Z: float = 0
    yp19_Z: float = 0
    src_ratio: float = Field(default=1, ge=0, le=1)


class SpeechSessionRequest(BaseModel):
    text: str
    audio_path: str
    reading: str | None = None
    fps: float = Field(default=30, gt=0)
    base_t: float | None = Field(default=None, ge=0)
    idle_emotion_mode: str | None = None


class ChatSpeakRequest(BaseModel):
    text: str
    reading: str | None = None
    character: str = "default"
    emotion: str = "default"
    text_language: str = "ja"
    fps: float = Field(default=30, gt=0)
    base_t: float | None = Field(default=None, ge=0)
    idle_emotion_mode: str | None = None
    speed: float | None = Field(default=None, gt=0, le=3)
    tts_params: dict[str, Any] | None = None
    # 視聴者識別 (レベルシステム用)。未指定でも動くよう任意。
    platform: str | None = None
    user_id: str | None = None
    author_name: str | None = None
    # 音声入力(STT)由来か通常のチャット入力かの区別。フロントが 'asr'/'chat' に正規化して
    # 送ってくる想定 (未指定含め、それ以外の値は normalize_chat_source() で 'chat' に丸める)。
    source: str | None = None
    # 入力ガード (input_guard.py) 用。フロントが 'youtube' / 'stt' / 'manual' を送る。
    # n-gram 判定は youtube のみに適用する。
    input_origin: str | None = None


class ChatCompleteSpeakRequest(ChatSpeakRequest):
    pass


def normalize_chat_source(request: ChatSpeakRequest) -> str:
    """brain /api/chat の ChatRequest.source (既定 'chat') に渡す値へ丸める。
    正規化は本来フロント側の責務だが、それ以外の値が来ても壊れないようここでも丸める。"""
    return "asr" if request.source == "asr" else "chat"


def build_tts_request_for_turn(
    request: ChatSpeakRequest,
    source_text: str,
    emotion_payload: dict | None = None,
) -> tuple[ChatSpeakRequest, str]:
    """Build the TTS request for one reply; the style params come from the character's voice settings."""
    clean_text = speech_text(source_text)
    tts_request = ChatSpeakRequest(
        text=clean_text,
        reading=clean_speech_markup(request.reading),
        character=request.character,
        emotion=request.emotion,
        text_language=request.text_language,
        fps=request.fps,
        base_t=request.base_t,
        idle_emotion_mode=request.idle_emotion_mode,
        speed=request.speed,
        tts_params=emotion_tts_params(emotion_payload) or None,
        platform=request.platform,
        user_id=request.user_id,
        author_name=request.author_name,
    )
    return tts_request, clean_text


class CudaGraphSettings(BaseModel):
    enabled: bool


class BiRefNetSettings(BaseModel):
    enabled: bool
    reuse_frames: int | None = None


class HybridAlphaSettings(BaseModel):
    enabled: bool
    # シードフィル方式の実行時トグル (省略時は現状維持)。目視で A/B するために
    # 再起動なしで切り替えられるようにしてある。
    seedfill: bool | None = None
    # u2netp 毎フレームマッティングの実行時トグル (省略時は現状維持)。インスタンス
    # 未初期化 (U2NETP_MATTING=0 で起動 or エンジン欠如で初期化失敗) のまま True に
    # しようとした場合は 409。
    u2netp: bool | None = None


class ImageRestorationSettings(BaseModel):
    enabled: bool | None = None
    mode: str | None = None


class LipImageSettings(BaseModel):
    enabled: bool


class FaceActionRequest(BaseModel):
    name: str
    timing: Literal["now", "after_speech"] = "now"


class ClientFpsReport(BaseModel):
    """canvasWindow (OBS ブラウザソース) が自分の実 fps を報告する。

    サーバー側の /perf/stats は「サーバーが何fpsで返せたか」しか分からず、
    実際に描画された fps はクライアント側にしかない (JPEG デコードと canvas 合成、
    到着順が入れ替わったフレームの破棄で 7-9ms 差がつく)。OBS のブラウザソースでは
    画面に FPS を焼き込むわけにいかないので、数値だけこちらへ送ってもらう。
    """
    face_fps: float
    canvas_fps: float | None = None
    label: str | None = None


class CropFactorSettings(BaseModel):
    crop_factor: float = Field(gt=0.5, le=5.0)


class IdleMotionSettings(BaseModel):
    settings: dict[str, float]


class IdleEmotionOverrideSettings(BaseModel):
    mode: str = "auto"


class VisemePresetSettings(BaseModel):
    visemes: dict[str, dict[str, float]]
    emotions: dict[str, dict[str, dict[str, float]]] = {}


class IdleAvatarSettings(BaseModel):
    avatar_path: str


class TtsDictionaryRequest(BaseModel):
    entries: dict[str, str]


class TtsDictionarySuggestionResolveRequest(BaseModel):
    word: str
    reading: str = ""
    action: str


class ProhibitedTermsDictionaryRequest(BaseModel):
    terms: list[str]


class ViewerUpdateRequest(BaseModel):
    """設定画面の視聴者情報ブラウザからの編集。渡されたフィールドだけ更新する。"""
    display_name: str | None = None
    name_registered: bool | None = None


@dataclass
class SpeechSession:
    session_id: str
    text: str
    audio_path: str
    reading: str | None
    duration_ms: float
    timeline: list[dict]
    fps: float
    base_t: float | None = None
    idle_emotion_mode: str | None = None
    pose_prepare_ms: float = SPEECH_READY_PREPARE_SECONDS * 1000
    # 発話中の頭部モーション曲線 (speech_head_motion.build_head_motion の戻り値)。
    # セッション作成時に音声から1回だけ事前計算する (build_speech_head_motion)。
    # None は「デコード失敗/無音などで曲線が作れなかった」を表し、頭部デルタ 0 で喋る。
    head_motion: dict | None = None
    # 発話中の瞬目リクエストのきっかけ時刻 (speech_head_motion.blink_cues、発話内秒・昇順)。
    # head_motion と同じくセッション作成時に1回だけ事前計算する。
    blink_cues: list[float] = field(default_factory=list)
    # blink_cues のうちまだ消化していない先頭インデックス (consume_blink_cues で進める)。
    # frame/pose 両経路がセッション共有のこの値を進めるので二重発火しない。
    blink_cue_index: int = 0
    # 発話が終わった後に再生する一過性の顔アクション名 (face_actions.FACE_ACTIONS のキー)。None なら無し。
    action: str | None = None
    # この発話の規定ポーズへのオフセット (speech_pose_offset の戻り値)。None ならオフセット無し。
    pose_offset: dict | None = None


def idle_normal_params(
    t: float,
    idle_emotion_mode: str | None = None,
    motion: dict | None = None,
    base_pose: dict | None = None,
) -> dict:
    """idle 表情の合成: 静的基準ポーズ (EMOTION_BASE_POSE) + FaceIdleEngine の動的デルタ (motion)。

    motion が None の場合はデルタ 0 (静的ポーズのみ) を返す。これによりサーバの
    生きたエンジンを持たない呼び出し元 (単体テスト等) でも決定論的に呼び出せる。
    実運用では ChatbotPortraitServer.tick_idle_engine() の戻り値を渡す。
    base_pose を渡すと idle_emotion_mode から再解決せずそれを静的基準ポーズとして使う
    (EmotionPoseBlender でブレンド中の基準ポーズを渡すためのもの)。None なら従来通り
    base_pose_for_idle_emotion(idle_emotion_mode) を使う。
    """
    base = base_pose if base_pose is not None else base_pose_for_idle_emotion(idle_emotion_mode)
    m = motion if motion is not None else ZERO_ENGINE_MOTION

    params = {
        "rotate_pitch": base["rotate_pitch"] + m["rotate_pitch"],
        "rotate_yaw": base["rotate_yaw"] + m["rotate_yaw"],
        "rotate_roll": base["rotate_roll"] + m["rotate_roll"],
        "blink": base["blink"] + m["blink"],
        "eyebrow": base["eyebrow"] + m["eyebrow_delta"],
        "wink": 0.0,
        "pupil_x": base["pupil_x"] + m["pupil_x"],
        "pupil_y": base["pupil_y"] + m["pupil_y"],
        **IDLE_NORMAL_MOUTH_PARAMS,
        "smile": base["smile"] + m["smile_delta"],
        "src_ratio": 1.0,
    }
    clamped = apply_final_pose_clamp(params)
    params.update(clamped)
    return params


def idle_motion_name() -> str:
    active = active_idle_emotion()
    return f"idle_{active[0]}" if active else "idle_normal"


# 発話終端 (duration 到達) にかけて頭部モーションのデルタを 0 へ収束させる
# フェードアウトの秒数 (speech_pose_params の duration 引数参照)。
SPEECH_MOTION_FADE_OUT_SECONDS = 0.5


def speech_eyebrow_from_blink(blink: float) -> float:
    return clamp_value(blink, (-20.0, 0.0)) * 0.2


def speech_ready_base_pose(
    base_t: float | None = None,
    idle_emotion_mode: str | None = None,
    base_pose: dict | None = None,
) -> dict:
    """発話用の静的な規定ポーズ。base_pose を渡すと idle_normal_params に転送し、
    blink 基準値も emotion_idle_blink_baseline(idle_emotion_mode) の代わりに
    base_pose["blink"] を使う (EmotionPoseBlender のブレンド中ポーズと整合させるため)。
    """
    base = idle_normal_params(base_t or 0.0, idle_emotion_mode, base_pose=base_pose)
    base["rotate_roll"] = SPEECH_READY_ROTATE_ROLL
    base["blink"] = base_pose["blink"] if base_pose is not None else emotion_idle_blink_baseline(idle_emotion_mode)
    base["eyebrow"] = speech_eyebrow_from_blink(base["blink"])
    return base


def speech_prepare_pose_params(
    t: float,
    base_t: float | None = None,
    idle_emotion_mode: str | None = None,
    motion: dict | None = None,
    base_pose: dict | None = None,
) -> dict:
    """base_pose を渡すと start/ready 双方 (idle_normal_params / speech_ready_base_pose) に
    転送し、blink 基準値も base_pose["blink"] を使う (speech_pose_params と同じ連携)。
    """
    m = motion if motion is not None else ZERO_ENGINE_MOTION
    # start は「今の顔」(idle エンジンのモーション込み) を起点にする。SPEECH_READY_PREPARE_SECONDS
    # を 0 にしたため通常セッションはこの関数を経由しなくなったが、pose_prepare_ms を
    # 明示的に渡すセッションでも遷移として機能するよう、生きたポーズを起点にしておく。
    start = idle_normal_params(base_t or 0.0, idle_emotion_mode, motion=m, base_pose=base_pose)
    ready = speech_ready_base_pose(base_t, idle_emotion_mode, base_pose=base_pose)
    alpha = smoothstep(t / SPEECH_READY_PREPARE_SECONDS) if SPEECH_READY_PREPARE_SECONDS > 0 else 1.0
    pose = apply_quat_to_params({}, quat_slerp(params_to_quat(start), params_to_quat(ready), alpha))
    pose.update({
        "pupil_x": start["pupil_x"] + (ready["pupil_x"] - start["pupil_x"]) * alpha,
        "pupil_y": start["pupil_y"] + (ready["pupil_y"] - start["pupil_y"]) * alpha,
        "blink": base_pose["blink"] if base_pose is not None else emotion_idle_blink_baseline(idle_emotion_mode),
    })
    pose["eyebrow"] = speech_eyebrow_from_blink(pose["blink"])
    return apply_final_pose_clamp(pose)


def speech_pose_params(
    t: float,
    base_t: float | None = None,
    idle_emotion_mode: str | None = None,
    motion: dict | None = None,
    blend_sec: float | None = None,
    base_pose: dict | None = None,
    duration: float | None = None,
    motion_scale: float = 1.0,
    head_motion: dict | None = None,
    ready_offset: dict | None = None,
    pitch_up_limit_deg: float | None = None,
) -> dict:
    """発話中のポーズ = live idle ポーズ → 規定ポーズ (ready) へのブレンド + 頭部モーション。

    t=0 (発話開始の瞬間) は「今の顔」(idle エンジンのモーション込みの live ポーズ) と一致させ、
    そこから blend_sec 秒かけて規定ポーズへ滑らかに遷移する。これにより発話開始時の瞬間移動
    (スナップ) を解消する。blend_sec 経過後は従来通り ready 基準 + 頭部モーションのみになる
    (=blend=1 で旧実装と完全互換)。
    base_pose を渡すと live/ready 双方 (idle_normal_params / speech_ready_base_pose) に転送する
    (EmotionPoseBlender のブレンド中ポーズと整合させるため)。
    head_motion はその t で既にサンプル済みの頭部モーションのデルタ (rotate_pitch/yaw/roll、
    speech_head_motion.sample_head_motion の戻り値) を渡す。省略時はデルタ 0
    (=speech_ready_base_pose のまま) になる。
    duration (発話全体の秒数) を渡すと、発話終端 (t -> duration) にかけて
    SPEECH_MOTION_FADE_OUT_SECONDS 秒で頭部モーションのデルタを 0 (=ready ポーズ) へ
    フェードアウトする。次の文のセッション t=0 (=live idle ポーズ) との継ぎ目で姿勢が
    跳ぶのを防ぐため。None なら従来通りフェードなし。
    motion_scale は頭部モーションのデルタ (3軸) 全体にかかる倍率 (既定 1.0、
    speech_head_motion_scale 設定から渡される)。
    ready_offset は speech_pose_offset の戻り値。ready ポーズの pitch/yaw/roll に足す。
    None なら従来どおり。
    pitch_up_limit_deg は ready ポーズの上向き (負の pitch) の上限 (度)。None なら無制限。
    live 側は切らないので発話開始時にスナップしない。
    """
    m = motion if motion is not None else ZERO_ENGINE_MOTION
    head_motion_delta = (
        head_motion if head_motion is not None else {"rotate_pitch": 0.0, "rotate_yaw": 0.0, "rotate_roll": 0.0}
    )
    motion_alpha = smoothstep(t / 0.2)
    if duration is not None:
        motion_alpha *= smoothstep((duration - t) / SPEECH_MOTION_FADE_OUT_SECONDS)
    resolved_blend_sec = SPEECH_POSE_BLEND_SECONDS if blend_sec is None else blend_sec

    # live: 発話開始の瞬間に画面に出ている「今の顔」(idle エンジンのモーション込み)。
    # ready: 発話用の静的な規定ポーズ (瞬目/眉は感情基準値に固定)。
    live = idle_normal_params(base_t or 0.0, idle_emotion_mode, motion=m, base_pose=base_pose)
    ready = speech_ready_base_pose(base_t, idle_emotion_mode, base_pose=base_pose)
    if ready_offset:
        for key in ("rotate_pitch", "rotate_yaw", "rotate_roll"):
            ready[key] += ready_offset.get(key, 0.0)
    if pitch_up_limit_deg is not None:
        ready["rotate_pitch"] = max(ready["rotate_pitch"], -pitch_up_limit_deg)
    blend = smoothstep(t / resolved_blend_sec) if resolved_blend_sec > 0 else 1.0

    base = apply_quat_to_params({}, quat_slerp(params_to_quat(live), params_to_quat(ready), blend))
    # blink/eyebrow/smile も同じ blend で live→ready を線形補間する。ここをしないと
    # blink (ひいては派生する eyebrow) だけ t=0 で ready の値に瞬間移動して跳ねる。
    # pupil_x/pupil_y (L3 注視) はここに含めない: m (エンジンのライブ注視量) は下で
    # base に対して常に加算するので、live 側にも m を含めた値をブレンドに混ぜると
    # blend<1 の間 m が二重に効いてしまう (発話開始直後だけ視線が奥に飛ぶ)。
    # 視線追従は元々ブレンド演出の対象外 (常に即時反映) なので、ready 基準のまま据え置く。
    for key in ("eyebrow", "smile", "blink"):
        base[key] = live[key] + (ready[key] - live[key]) * blend
    base["pupil_x"] = ready["pupil_x"]
    base["pupil_y"] = ready["pupil_y"]

    motion_delta = {
        "rotate_pitch": head_motion_delta["rotate_pitch"] * motion_alpha * motion_scale,
        "rotate_yaw": head_motion_delta["rotate_yaw"] * motion_alpha * motion_scale,
        "rotate_roll": head_motion_delta["rotate_roll"] * motion_alpha * motion_scale,
    }
    pose = apply_quat_to_params({}, quat_multiply(params_to_quat(base), params_to_quat(motion_delta)))
    pose.update({
        # L3 (注視) のみ発話中も適用。頭部は既存の speech モーションを優先し、
        # 姿勢シフト (L2) は発話中は使わない (エンジン自体は裏で回り続ける)。
        "pupil_x": base["pupil_x"] + m["pupil_x"],
        "pupil_y": base["pupil_y"] + m["pupil_y"],
        # L4 (瞬目): ベースの半目基準値と、エンジンの瞬目イベントのどちらか
        # より閉じている方を採用する (満瞬目がベース基準を上書きする)。
        "blink": min(base["blink"], m["blink"]),
    })
    pose["eyebrow"] = speech_eyebrow_from_blink(pose["blink"])
    return apply_final_pose_clamp(pose)


def clamp_value(value: float, value_range: tuple[float, float]) -> float:
    return max(value_range[0], min(value_range[1], value))


def apply_pointer_gaze(
    params: dict,
    gaze_x: float = 0.0,
    gaze_y: float = 0.0,
    gaze_roll: float | None = None,
    replace_head_pose: bool = False,
) -> dict:
    gaze_x = clamp_value(gaze_x, (-1.0, 1.0))
    gaze_y = clamp_value(gaze_y, (-1.0, 1.0))
    if abs(gaze_x) < 0.001 and abs(gaze_y) < 0.001 and gaze_roll is None:
        return params

    next_params = dict(params)
    pupil_x_base = 0.0 if replace_head_pose else float(next_params.get("pupil_x", 0.0))
    pupil_y_base = 0.0 if replace_head_pose else float(next_params.get("pupil_y", 0.0))
    rotate_yaw_base = 0.0 if replace_head_pose else float(next_params.get("rotate_yaw", 0.0))
    rotate_pitch_base = 0.0 if replace_head_pose else float(next_params.get("rotate_pitch", 0.0))

    next_params["pupil_x"] = clamp_value(
        pupil_x_base + gaze_x * POINTER_GAZE_WEIGHTS["pupil_x"],
        POINTER_GAZE_LIMITS["pupil_x"],
    )
    next_params["pupil_y"] = clamp_value(
        pupil_y_base + gaze_y * POINTER_GAZE_WEIGHTS["pupil_y"],
        POINTER_GAZE_LIMITS["pupil_y"],
    )
    pitch_weight = POINTER_GAZE_UP_PITCH_WEIGHT if gaze_y < 0.0 else POINTER_GAZE_WEIGHTS["rotate_pitch"]
    base_pose = {
        "rotate_pitch": rotate_pitch_base,
        "rotate_yaw": rotate_yaw_base,
        "rotate_roll": float(next_params.get("rotate_roll", 0.0)),
    }
    gaze_delta = {
        "rotate_pitch": gaze_y * pitch_weight,
        "rotate_yaw": gaze_x * POINTER_GAZE_WEIGHTS["rotate_yaw"],
        "rotate_roll": 0.0,
    }
    next_params = apply_quat_to_params(next_params, quat_multiply(params_to_quat(base_pose), params_to_quat(gaze_delta)))
    next_params["rotate_yaw"] = clamp_value(next_params["rotate_yaw"], POINTER_GAZE_LIMITS["rotate_yaw"])
    next_params["rotate_pitch"] = clamp_value(next_params["rotate_pitch"], POINTER_GAZE_LIMITS["rotate_pitch"])
    if gaze_roll is not None:
        next_params["rotate_roll"] = clamp_value(float(gaze_roll), (-20.0, 20.0))
    return next_params


class PerfTracker:
    def __init__(self, max_samples: int = 300):
        self.samples = deque(maxlen=max_samples)

    def record(
        self,
        route: str,
        image_format: str,
        render_ms: float,
        encode_ms: float,
        endpoint_ms: float,
        payload_size: int,
    ) -> None:
        self.samples.append(
            {
                "route": route,
                "format": image_format,
                "render_ms": render_ms,
                "encode_ms": encode_ms,
                "endpoint_ms": endpoint_ms,
                "overhead_ms": max(0.0, endpoint_ms - render_ms - encode_ms),
                "payload_size": payload_size,
                "created_at": time.time(),
            }
        )

    def snapshot(self) -> dict:
        samples = list(self.samples)
        if not samples:
            return {"count": 0, "routes": {}, "recent": []}

        def summarize(route_samples: list[dict]) -> dict:
            count = len(route_samples)
            totals = {
                "render_ms": sum(sample["render_ms"] for sample in route_samples),
                "encode_ms": sum(sample["encode_ms"] for sample in route_samples),
                "endpoint_ms": sum(sample["endpoint_ms"] for sample in route_samples),
                "overhead_ms": sum(sample["overhead_ms"] for sample in route_samples),
                "payload_size": sum(sample["payload_size"] for sample in route_samples),
            }
            endpoint_values = [sample["endpoint_ms"] for sample in route_samples]
            # 顔フレームはエンコードをスレッドに出し、その間に次の要求を描画するので
            # (prepare_frame_encode)、endpoint_ms は「次フレームの描画待ち」を含む応答遅延になる。
            # estimated_fps はもう実 fps ではない -- 実 fps は /debug/client_fps で見る。
            avg_endpoint_ms = totals["endpoint_ms"] / count
            return {
                "count": count,
                "avg_render_ms": round(totals["render_ms"] / count, 2),
                "avg_encode_ms": round(totals["encode_ms"] / count, 2),
                "avg_overhead_ms": round(totals["overhead_ms"] / count, 2),
                "avg_endpoint_ms": round(avg_endpoint_ms, 2),
                "max_endpoint_ms": round(max(endpoint_values), 2),
                "estimated_fps": round(1000.0 / avg_endpoint_ms, 2) if avg_endpoint_ms > 0 else 0.0,
                "avg_payload_kb": round((totals["payload_size"] / count) / 1024, 1),
            }

        routes: dict[str, list[dict]] = {}
        for sample in samples:
            routes.setdefault(sample["route"], []).append(sample)

        return {
            "count": len(samples),
            "overall": summarize(samples),
            "routes": {route: summarize(route_samples) for route, route_samples in routes.items()},
            "recent": samples[-10:],
        }

    def clear(self) -> None:
        self.samples.clear()


def prepare_frame_encode(
    server: "ChatbotPortraitServer", image: np.ndarray, image_format: str, pack_mask: bool
) -> Callable[[], tuple[bytes, float]]:
    """描画直後にイベントループ上で呼び、マスクを取ってから「マスク合成 + エンコード」を返す。

    返した関数は numpy/cv2/PIL だけの処理なので別スレッドで呼んでよい。顔フレームの経路は
    これを asyncio.to_thread に出し、その間にループが次の要求の描画を始める (フロントは常に
    2 枚まで同時に要求している)。マスク取得だけはここで済ませる -- hybrid_alpha は
    inferencer.last_warp_meta を読むので、次の描画と並行させると別フレームの flow を拾う。
    返り値の encode_ms にはマスク取得の時間も含める (以前の計測と同じ範囲)。
    """
    start = time.perf_counter()
    mask = None
    packed = False
    if pack_mask and server.matting_active():
        mask = server._compute_mask(image)
        packed = image_format != "PNG"
    mask_ms = (time.perf_counter() - start) * 1000

    def encode() -> tuple[bytes, float]:
        encode_start = time.perf_counter()
        frame = image
        if mask is not None:
            # PNG はアルファチャンネルを持てるので、JPEG 用の packed (RGB+マスク
            # 連結) ではなく RGBA に直接焼き込む (composite_frame_with_alpha)。
            # フロントはこれを見て白キー/de-fringe を丸ごとスキップする。
            frame = whiten_background(image, mask)
            if image_format == "PNG":
                frame = composite_frame_with_alpha(frame, mask, defringe=True)
            else:
                frame = pack_frame_with_mask(frame, mask)
        # packed の品質は PACKED_JPEG_QUALITY で調整可 (品質/fps トレードオフ検証用)。
        # q80 は顔の圧縮ノイズが知覚された (2026-07-18)。エンコードは q95 でも
        # 0.5ms で不変、コストはペイロード増 (q85=40KB → q95=60KB) のデコード側のみ。
        encoded = server.encode_image(
            frame, image_format, quality=PACKED_JPEG_QUALITY if packed else 80
        )
        return encoded, mask_ms + (time.perf_counter() - encode_start) * 1000

    return encode


async def finish_deferred_frame(
    pending: "PendingDownload | np.ndarray",
    post: Callable[[np.ndarray], Callable[[], tuple[bytes, float]]],
    start: float,
) -> tuple[bytes, float, float]:
    """defer=True で起動まで済ませたフレームを仕上げ、(encoded, render_ms, encode_ms) を返す。

    GPU の完了待ちとエンコードはスレッドで行い、その間ループは前のフレームの応答を返して次の要求の
    描画を起動できる (次のフレームのカーネルは GPU 上で今のフレームの残りの後ろに並ぶ)。post
    (発話のモーションブラー + マスク取得) は状態を触るのでループ上で呼ぶ。render_ms は画像が
    CPU に届くまでの時間。
    """
    if isinstance(pending, PendingDownload):
        image, done_at = await asyncio.to_thread(lambda: (pending.wait(), time.perf_counter()))
    else:  # GPU paste-back 以外の経路 (restoration full 等) は同期で numpy が返っている
        image, done_at = pending, time.perf_counter()
    encode = post(image)
    encoded, encode_ms = await asyncio.to_thread(encode)
    return encoded, (done_at - start) * 1000, encode_ms


class ChatbotPortraitServer:
    def __init__(
        self,
        avatar_path: str,
        crop_factor: float,
        use_tensorrt_hybrid: bool = False,
        tensorrt_engine_dir: str | None = None,
    ):
        self.avatar_path = str(Path(avatar_path))
        self.default_avatar_path = self.avatar_path
        # One portrait serves both idle and speech, unless "lip 画像を使う" is on (_preload_lip).
        self.lip_avatar_path = self.avatar_path
        self.lip_image_enabled = lip_image_on_at_start(self.avatar_path)
        self.crop_factor = crop_factor
        self.started_at = time.perf_counter()
        self.inferencer = LivePortraitInferencer(
            model_dir=MODELS_DIR,
            output_dir=OUTPUTS_DIR,
            use_tensorrt_hybrid=use_tensorrt_hybrid,
            tensorrt_engine_dir=tensorrt_engine_dir,
        )
        # stitching -> warp_decode -> paste-back を CUDA Graph で再生する (CudaGraphRenderer)。
        # 撮影直後に eager と完全一致しなければ自動で eager に戻る。PUT /debug/cuda_graph で切替可。
        self.inferencer.use_cuda_graph = os.environ.get("LIVEPORTRAIT_CUDA_GRAPH", "1").strip().lower() not in (
            "0", "false", "off"
        )
        self.inferencer.preload_chatbot_avatar(
            avatar_path=self.avatar_path,
            crop_factor=crop_factor,
            warmup=True,
        )
        self.idle_psi = self.inferencer.psi
        self._preload_lip()
        self.sessions: dict[str, SpeechSession] = {}
        self.motion_blur_state: dict[str, tuple[float, np.ndarray]] = {}
        # 発話の最後に描いた最終ポーズ (gaze 適用後) と、その時刻 (time.monotonic())。
        # 発話終了直後の idle フレームをここからブレンドして戻すために使う。
        self.last_speech_pose: dict | None = None
        self.last_speech_pose_at: float = 0.0
        # 再生待ち/再生中の action: (名前, 発話終了からの経過秒, その時の time.monotonic())。
        # current_action_params() が更新する。
        self.last_action: tuple[str, float, float] | None = None
        # 最後に発話フレームを描いた時刻 (monotonic) と、次の発話に付ける予約 action (名前, 期限)。
        # どちらも POST /face/action が使う。
        self.last_speech_frame_at: float = 0.0
        self.pending_face_action: tuple[str, float] | None = None
        self.image_restoration_mode = "off"
        # canvasWindow から報告された実 fps (POST /debug/client_fps)。
        self.client_fps: dict | None = None
        self.session_dir = Path(OUTPUTS_DIR) / "speech_sessions"
        self.reset_session_dir()
        # TTS API のベースURL。既定は start.ps1 が起動する Style-Bert-VITS2 か Irodori-TTS の /tts ブリッジ (:5003)。
        self.tts_base_url = os.environ.get("TTS_URL", "http://127.0.0.1:5003").rstrip("/")
        # TTS エンジン種別 (Start-ChatbotAPI.ps1 の -TtsEngine が渡る。表示・判定用)。
        self.tts_engine = os.environ.get("TTS_ENGINE", "style_bert").lower()
        # brain (character persona, emotion, memory) endpoint.
        self.brain_base_url = os.environ.get("BRAIN_URL", "http://127.0.0.1:8765").rstrip("/")
        self.last_brain_emotion: dict | None = None
        self.tts_parallel_workers = 1
        self.perf = PerfTracker()
        self.last_face_motion = {
            "rotate_pitch": 0.0,
            "rotate_yaw": 0.0,
            "rotate_roll": 0.0,
            "updated_at": time.time(),
        }
        # idle/発話中の表情モーション (呼吸・姿勢・注視・瞬目・表情微揺の5レイヤー合成)。
        # サーバに1個だけ持ち、idle と speech の両レンダリング経路で共有する
        # (瞬目や注視の連続性を保つため)。
        self.face_idle_engine = face_idle_engine.FaceIdleEngine() if face_idle_engine else None
        self.idle_engine_last_time = time.perf_counter()
        # 最後に発話経路から tick した時刻 (tick_idle_engine の発話中判定用)。
        self.last_speech_tick_at = float("-inf")
        # 感情基準ポーズ (EMOTION_BASE_POSE) の切替を時間ブレンドする状態。1個だけ持ち、
        # blended_base_pose() 経由で idle/speech 両方のレンダリング経路から共有する
        # (face_idle_engine と同じ「サーバに1個だけ」パターン)。
        self.emotion_pose_blender = EmotionPoseBlender()
        # BiRefNet background matting (optional; frames stay plain 512 RGB when off).
        self.matting: BiRefNetMatting | None = None
        # 非同期マスク (BIREFNET_ASYNC=1 既定): ワーカースレッドが常時最新フレームの
        # マスクを再計算し、フレーム側は直近の完成マスクを即使う。BIREFNET_DEVICE を
        # cuda:1 (3060) にすると描画 GPU がマッティングで一切止まらなくなる。
        self.matting_worker: AsyncBiRefNetMatting | None = None
        # ハイブリッドアルファ (hybrid_alpha.py): 毎フレームBiRefNetを回す代わりに
        # ソースアルファをLivePortraitのdense flowでワープする方式。有効時は
        # BiRefNetモデル自体はロードする (アバター切替時のソースアルファ生成に使う)
        # が、非同期ワーカーは起動しない (毎フレーム推論が不要になるため)。
        self.hybrid_alpha_enabled = os.environ.get("HYBRID_ALPHA", "0").strip().lower() in (
            "1", "true", "yes", "on",
        )
        # 同期時のマスク間引き: 推論は reuse_frames フレームに1回だけ行い、残りは
        # 直近のマスクを再利用する。1 で毎フレーム推論 (従来挙動)。非同期時は不使用。
        self.mask_reuse_frames = max(1, int(os.environ.get("BIREFNET_REUSE_FRAMES", "2")))
        self._mask_reuse_left = 0
        self._cached_mask: np.ndarray | None = None
        # u2netp 毎フレームマッティング (U2NETP_MATTING=1): 小型モデル+TensorRTで
        # 毎フレーム実推論しても~5msで済む (2026-08 ベンチ、RTX5070/sm_120)。
        # BIREFNET_ENABLED との組み合わせで挙動が変わる:
        #   U2NETP_MATTING=1, BIREFNET_ENABLED=0 → u2netp のみ。BiRefNet を
        #     ロードしないので VRAM を ~970MB 節約できる (本番想定)。
        #   U2NETP_MATTING=1, BIREFNET_ENABLED=1 → 両方ロード。u2netp を優先しつつ
        #     PUT /debug/hybrid_alpha {"u2netp":false} で hybrid_alpha 側へ即座に
        #     切り替えられる (実配信で目視 A/B するため)。
        # エンジン欠如などで初期化に失敗した場合はサーバを落とさず、従来経路
        # (BiRefNet/フロント白キー) にフォールバックする。
        self.u2netp: U2NetPMatting | None = None
        self.u2netp_enabled = False
        if os.environ.get("U2NETP_MATTING", "0").strip().lower() in ("1", "true", "yes", "on"):
            try:
                self.u2netp = U2NetPMatting()
                warm_frame = np.array(Image.open(self.avatar_path).convert("RGB"))
                self.u2netp.warm(warm_frame)
                self.u2netp_enabled = True
                print(f"[u2netp] enabled, per-frame TensorRT matting on {self.u2netp.device}")
            except Exception as exc:
                print(f"[u2netp] disabled (init failed): {exc}")
                self.u2netp = None
                self.u2netp_enabled = False

        self.birefnet_wanted = False
        self.birefnet_loading = False
        self.birefnet_error: str | None = None
        birefnet_requested = saved_birefnet_choice()
        if birefnet_requested is None:
            birefnet_requested = os.environ.get("BIREFNET_ENABLED", "0").strip().lower() in (
                "1", "true", "yes", "on",
            )
        # hybrid_alpha が両アバターとも手作業切り抜き PNG から α を取れるなら、
        # BiRefNet は要らない (VRAM 節約)。判定は拡張子ではなく実際に読めるかで行う
        # -- avatar.jpg のような従来 JPG アバターは load_avatar_alpha が None を
        # 返すので、その場合は BiRefNet ロードにフォールバックする。
        hybrid_png_covers_both = self.hybrid_alpha_enabled and (
            hybrid_alpha.load_avatar_alpha(self.avatar_path) is not None
            and hybrid_alpha.load_avatar_alpha(self.lip_avatar_path) is not None
        )
        if self.hybrid_alpha_enabled and (birefnet_requested or not hybrid_png_covers_both):
            # 直後のソースアルファ計算でモデルを使うので、読み込みを待つ。
            self.birefnet_wanted = True
            self._load_birefnet()
        elif birefnet_requested:
            self.set_birefnet(True)

        if self.hybrid_alpha_enabled:
            self._compute_hybrid_src_alpha(self.idle_psi, self.avatar_path)
            self._compute_hybrid_src_alpha(self.lip_psi, self.lip_avatar_path)
            idle_source = "png" if getattr(self.idle_psi, "src_alpha_from_png", False) else (
                "birefnet" if getattr(self.idle_psi, "src_alpha", None) is not None else None
            )
            lip_source = "png" if getattr(self.lip_psi, "src_alpha_from_png", False) else (
                "birefnet" if getattr(self.lip_psi, "src_alpha", None) is not None else None
            )
            print(
                f"[hybrid_alpha] enabled, idle_source={idle_source}, lip_source={lip_source}, "
                f"birefnet_loaded={self.matting is not None}"
            )

    def _load_birefnet(self) -> None:
        try:
            matting = BiRefNetMatting()
            warm_frame = np.array(Image.open(self.avatar_path).convert("RGB"))
            if not self.hybrid_alpha_enabled and os.environ.get("BIREFNET_ASYNC", "1").strip().lower() in ("1", "true", "yes", "on"):
                # BIREFNET_WORKERS=2: second model instance pipelines
                # inferences ping-pong style -- mask refresh interval
                # approaches half of one inference at the cost of ~450MB
                # extra VRAM. Latency per mask is unchanged.
                workers = max(1, int(os.environ.get("BIREFNET_WORKERS", "1")))
                extra = [BiRefNetMatting() for _ in range(workers - 1)]
                self.matting_worker = AsyncBiRefNetMatting(matting, extra, warm_frame=warm_frame)
                print(f"[birefnet] async mask worker x{workers} started on {matting.device}")
            else:
                matting.warm(warm_frame)
            # matting を入れた瞬間から描画側が使い始めるので、ワーカーの後に入れる。
            self.matting = matting
            # 読み込み中にオフへ戻されていればオフにする。
            matting.enabled = self.birefnet_wanted
            self.birefnet_error = None
        except Exception as exc:
            print(f"[birefnet] disabled (init failed): {exc}")
            self.birefnet_error = str(exc) or type(exc).__name__
        finally:
            self.birefnet_loading = False

    def set_birefnet(self, enabled: bool) -> None:
        """BiRefNet の切り替え。初回のオンは裏でモデルを読み込み (未取得ならダウンロードも)、その間は
        マスク無しで描画を続ける。オフにしてもモデルは VRAM に残る (次の起動では読み込まない)。"""
        self.birefnet_wanted = enabled
        if self.matting is not None:
            self.matting.enabled = enabled
            self.invalidate_mask_cache()
        elif enabled and not self.birefnet_loading:
            self.birefnet_loading = True
            self.birefnet_error = None
            threading.Thread(target=self._load_birefnet, daemon=True, name="birefnet-load").start()

    def birefnet_state(self) -> str:
        if not self.birefnet_wanted:
            return "off"
        if self.birefnet_loading:
            return "loading"
        return "on" if self.matting is not None else "error"

    def matting_active(self) -> bool:
        if getattr(self, "u2netp", None) is not None and getattr(self, "u2netp_enabled", False):
            return True
        if self.matting is not None:
            return self.matting.enabled
        # BiRefNet 未ロード (hybrid_alpha が PNG ソースアルファのみで運用中、
        # __init__ 参照) でも、ソースアルファさえ用意できていれば hybrid_mask は
        # 動く。matting が無いので matting.enabled に相当するスイッチが無く、
        # hybrid_alpha_enabled 自体をオンオフとして扱う。
        if getattr(self, "hybrid_alpha_enabled", False):
            return (
                getattr(self.idle_psi, "src_alpha", None) is not None
                or getattr(self.lip_psi, "src_alpha", None) is not None
            )
        return False

    def invalidate_mask_cache(self) -> None:
        self._cached_mask = None
        self._mask_reuse_left = 0
        if self.matting_worker is not None:
            self.matting_worker.invalidate()

    def _compute_hybrid_src_alpha(self, psi, avatar_path: str | None = None) -> None:
        """hybrid_alpha 有効時のみ、指定 psi にソースアルファを計算して付与する。
        avatar_path は psi に対応するアバターファイル (idle→self.avatar_path,
        lip→self.lip_avatar_path) を渡す -- 手作業切り抜き PNG ならそちらが
        優先され、BiRefNet を呼ばずに済む (compute_src_alpha 参照)。matting が
        None でも avatar_path から α が取れれば動く。アバター切替のたびに
        idle_psi / lip_psi それぞれに対して呼ぶ。失敗しても例外は握りつぶす --
        pack_with_mask 側の None フォールバック (従来の同期 BiRefNet 経路) が吸収する。
        """
        if not self.hybrid_alpha_enabled or psi is None:
            return
        try:
            hybrid_alpha.compute_src_alpha(self.matting, psi, avatar_path)
        except Exception as exc:
            print(f"[hybrid_alpha] compute_src_alpha failed: {exc}")

    def _compute_mask(self, image: np.ndarray) -> np.ndarray | None:
        """pack_with_mask / composite_with_mask 共通のマスク取得元選択。

        pack (JPEG 用、右にマスクを連結) と composite (PNG 用、RGBA に焼き込む)
        でマスクの取得元・キャッシュ挙動は同一であるべきなので、選択ロジック
        自体をここに寄せる (以前は pack_with_mask に一本化されていた)。
        マスクが用意できなければ None (呼び出し側は無加工の image で
        フロントの白キーにフォールバックさせる)。
        """
        # u2netp (U2NETP_MATTING=1): 毎フレーム実推論だが小型モデル+TensorRTで
        # 十分軽い。有効時は hybrid_alpha/BiRefNet より優先する。
        if getattr(self, "u2netp", None) is not None and getattr(self, "u2netp_enabled", False):
            return self.u2netp.infer(image)
        # ハイブリッドアルファ (HYBRID_ALPHA=1): 毎フレームBiRefNetを回さず、
        # dense flow でワープしたソースアルファ + 白キーで合成する。ソースアルファは
        # PNG (手作業切り抜き) か BiRefNet 推定のどちらか (compute_src_alpha 参照)
        # -- ここでは matting の有無を問わない (PNG のみの運用では self.matting が
        # None のまま)。warp_meta やソースアルファが未準備なら None が返るので、
        # 以降の従来経路 (同期/非同期 BiRefNet) にフォールバックする。
        if getattr(self, "hybrid_alpha_enabled", False):
            warp_meta = getattr(self.inferencer, "last_warp_meta", None)
            hybrid_mask = hybrid_alpha.hybrid_mask(image, warp_meta)
            if hybrid_mask is not None:
                return hybrid_mask
        # 非同期時: ワーカーが裏で常時更新する直近マスクを即使う (フレームは
        # BiRefNet を待たない)。コールドスタート/アバター切替直後だけ同期推論。
        if self.matting_worker is not None:
            return self.matting_worker.get_mask(image)
        # 同期時: 時間ベースの間引き再利用。かつて撤去したポーズキー・キャッシュ
        # (/hair 切替後に古い形のマスクを恒久的に返し続ける) と違い、ずれても
        # 最大 reuse_frames-1 フレームで自己修復し、切替時は set_idle_avatar が
        # invalidate_mask_cache() で即無効化する。
        if self.matting is None:
            # hybrid_alpha が PNG のみで動いていて (BiRefNet 未ロード)、かつ
            # 対象 psi の src_alpha がまだ準備できていない場合にここへ来る
            # (matting_active() は idle/lip のどちらかが準備済みなら True を返す
            # ため、両方未準備の一瞬の隙間で起こりうる)。マスク無しを返す。
            return None
        mask = self._cached_mask
        if mask is None or mask.shape != image.shape[:2] or self._mask_reuse_left <= 0:
            mask = self.matting.infer(image)
            self._cached_mask = mask
            self._mask_reuse_left = self.mask_reuse_frames - 1
        else:
            self._mask_reuse_left -= 1
        return mask

    def pack_with_mask(self, image: np.ndarray) -> np.ndarray:
        mask = self._compute_mask(image)
        if mask is None:
            return image
        return pack_frame_with_mask(image, mask)

    def composite_with_mask(self, image: np.ndarray) -> np.ndarray:
        # PNG 配信専用: packed (RGB+マスク連結) の代わりに RGBA へ焼き込む。
        # マスク未取得時は pack_with_mask と同じく無加工 (RGB) を返し、
        # 呼び出し側 (render_encoded/render_session_frame) が packed=False の
        # まま JPEG 相当の扱いにフォールバックする。
        mask = self._compute_mask(image)
        if mask is None:
            return image
        return composite_frame_with_alpha(image, mask, defringe=True)

    def reset_session_dir(self) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        removed = 0
        for child in self.session_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
            removed += 1
        if removed:
            print(f"Cleared {removed} old speech session item(s): {self.session_dir}")

    def current_idle_time(self) -> float:
        return time.perf_counter() - self.started_at

    def set_crop_factor(self, crop_factor: float) -> None:
        self.crop_factor = crop_factor
        self.inferencer.preload_chatbot_avatar(
            avatar_path=self.avatar_path,
            crop_factor=crop_factor,
            warmup=True,
        )
        self.idle_psi = self.inferencer.psi
        self._compute_hybrid_src_alpha(self.idle_psi, self.avatar_path)
        self._preload_lip()
        self._compute_hybrid_src_alpha(self.lip_psi, self.lip_avatar_path)

    def _preload_lip(self) -> None:
        """Prepare lip_psi (the face drawn while speaking) from the lip image or the face image.

        A lip image that is missing or has no detectable face turns the option off instead of
        stopping the server: the face image is used, and lip_image_error says why.
        """
        self.lip_image_error = None
        lip_image = find_lip_image() if self.lip_image_enabled else None
        try:
            if self.lip_image_enabled and lip_image is None:
                raise FileNotFoundError(f"lip.png / lip.jpg not found in {LIP_IMAGE_DIR}")
            self._preload_lip_source(lip_image)
        except Exception as exc:
            if not self.lip_image_enabled:
                raise
            print(f"[lip_image] disabled: {exc}")
            self.lip_image_enabled = False
            self.lip_image_error = str(exc)
            self._preload_lip_source(None)
        finally:
            self.inferencer.psi = self.idle_psi

    def _preload_lip_source(self, lip_image: Path | None) -> None:
        source = self.avatar_path
        if lip_image is not None:
            # Same size as the face image: another size would re-capture the CUDA graph at every
            # switch between idle and speech (a visible stall).
            source = image_path_to_array(str(lip_image))[0]
            height, width = self.idle_psi.src_rgb.shape[:2]
            if source.shape[:2] != (height, width):
                if abs(source.shape[1] / source.shape[0] - width / height) > 0.01:
                    raise ValueError("the lip image must have the same aspect ratio as the face image")
                source = np.array(Image.fromarray(source).resize((width, height), Image.LANCZOS))
            # detect_face falls back to the whole picture, which would animate something else than the face.
            find_faces = self.inferencer.get_face_bboxes
            if len(find_faces(source)) == 0 and len(find_faces(self.idle_psi.src_rgb)) > 0:
                raise ValueError("no face found in the lip image")
        self.inferencer.preload_chatbot_avatar(avatar_path=source, crop_factor=self.crop_factor, warmup=True)
        self.lip_psi = self.inferencer.psi
        self.lip_avatar_path = str(lip_image or self.avatar_path)

    def set_lip_image(self, enabled: bool) -> None:
        """Switch the speaking face. Raises ValueError (and stays off) if the lip image cannot be used."""
        self.lip_image_enabled = enabled
        self._preload_lip()
        self._compute_hybrid_src_alpha(self.lip_psi, self.lip_avatar_path)
        self.invalidate_mask_cache()
        if enabled and not self.lip_image_enabled:
            raise ValueError(self.lip_image_error)

    def reload_idle_avatar(self) -> None:
        self.inferencer.preload_chatbot_avatar(
            avatar_path=self.avatar_path,
            crop_factor=self.crop_factor,
            warmup=True,
        )
        self.idle_psi = self.inferencer.psi
        self._compute_hybrid_src_alpha(self.idle_psi, self.avatar_path)
        self.inferencer.psi = self.idle_psi

    def set_idle_avatar(self, avatar_path: str) -> dict:
        next_avatar_path = Path(avatar_path)
        if not next_avatar_path.exists():
            raise FileNotFoundError(str(next_avatar_path))

        self.avatar_path = str(next_avatar_path)
        self.invalidate_mask_cache()
        self.reload_idle_avatar()
        self._preload_lip()
        self._compute_hybrid_src_alpha(self.lip_psi, self.lip_avatar_path)
        return {
            "avatar_path": self.avatar_path,
            "lip_avatar_path": self.lip_avatar_path,
            "crop_factor": self.crop_factor,
        }

    @staticmethod
    def _save_uploaded_image(data: bytes, filename: str, prefix: str, upload_dir: Path) -> Path:
        suffix = Path(filename or "").suffix.lower()
        if suffix not in AVATAR_UPLOAD_SUFFIXES:
            raise ValueError(f"unsupported image type: {suffix or '(none)'} (use PNG, JPEG or WebP)")
        if not data:
            raise ValueError("empty file")
        if len(data) > AVATAR_UPLOAD_MAX_BYTES:
            raise ValueError("image is larger than 30 MB")
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
        except Exception as exc:
            raise ValueError(f"not a readable image: {exc}") from exc
        upload_dir.mkdir(parents=True, exist_ok=True)
        # A new name per upload: the alpha/mask caches are keyed by path.
        path = upload_dir / f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}{suffix}"
        path.write_bytes(data)
        return path

    def load_lip_image(self, data: bytes, filename: str, upload_dir: Path = AVATAR_UPLOAD_DIR) -> dict:
        """Save an image sent from the browser, use it as the speaking face, and turn the option on."""
        path = self._save_uploaded_image(data, filename, "lip", upload_dir)
        try:
            self._preload_lip_source(path)
        except Exception:
            # e.g. no face found: keep speaking with the previous image (lip_psi is replaced only on success).
            path.unlink(missing_ok=True)
            raise
        finally:
            self.inferencer.psi = self.idle_psi
        self.lip_image_enabled = True
        self.lip_image_error = None
        self._compute_hybrid_src_alpha(self.lip_psi, self.lip_avatar_path)
        self.invalidate_mask_cache()
        return {"lip_avatar_path": self.lip_avatar_path, "lip_image_enabled": True, "lip_image_error": None}

    def load_avatar_image(self, data: bytes, filename: str, upload_dir: Path = AVATAR_UPLOAD_DIR) -> dict:
        """Save an image sent from the browser and switch the face to it."""
        path = self._save_uploaded_image(data, filename, "face", upload_dir)
        previous = (self.avatar_path, self.lip_avatar_path, self.idle_psi, self.lip_psi)
        try:
            return self.set_idle_avatar(str(path))
        except Exception:
            # e.g. no face detected: keep showing the previous face.
            self.avatar_path, self.lip_avatar_path, self.idle_psi, self.lip_psi = previous
            self.inferencer.psi = self.idle_psi
            self.invalidate_mask_cache()
            path.unlink(missing_ok=True)
            raise

    def render_encoded(
        self,
        request: ExpressionRequest,
        image_format: str,
        use_lip_avatar: bool = False,
        pack_mask: bool = False,
        defer: bool = False,
    ):
        """(encoded, render_ms, encode_ms) を返す。defer=True なら描画の起動までを済ませ、
        残り (GPU 待ち・マスク・エンコード) を行うコルーチンを返す (finish_deferred_frame)。"""
        start = time.perf_counter()
        # hybrid_alpha は後処理で inferencer.last_warp_meta を読む。非同期ダウンロードにすると後処理の前に
        # 次フレームの起動 (CUDA Graph なら静的バッファの上書き) が挟まるので、その時だけ同期で落とす。
        image = self.render_array(
            request, use_lip_avatar=use_lip_avatar, defer_download=defer and not self.hybrid_alpha_enabled
        )

        def post(frame: np.ndarray):
            return prepare_frame_encode(self, frame, image_format, pack_mask)

        if defer:
            return finish_deferred_frame(image, post, start)
        render_ms = (time.perf_counter() - start) * 1000
        encoded, encode_ms = post(image)()
        return encoded, render_ms, encode_ms

    def render_array(
        self, request: ExpressionRequest, use_lip_avatar: bool = False, defer_download: bool = False
    ):
        """描画した numpy を返す。defer_download=True なら GPU の完了を待たずに
        PendingDownload を返すことがある (GPU paste-back 経路のとき)。"""
        self.inferencer.psi = self.lip_psi if use_lip_avatar else self.idle_psi
        self.last_face_motion = {
            "rotate_pitch": float(request.rotate_pitch),
            "rotate_yaw": float(request.rotate_yaw),
            "rotate_roll": float(request.rotate_roll),
            "updated_at": time.time(),
        }
        image = self.inferencer.render_chatbot_expression(
            **request.model_dump(),
            enable_image_restoration=self.image_restoration_mode if self.image_restoration_mode != "off" else False,
            defer_download=defer_download,
        )
        if isinstance(image, PendingDownload):
            return image
        if isinstance(image, (str, Path)):
            return np.array(Image.open(image).convert("RGB"))
        return image

    @staticmethod
    def encode_image(image: np.ndarray, image_format: str, quality: int = 80) -> bytes:
        buffer = io.BytesIO()
        pil_image = Image.fromarray(image)
        if image_format == "JPEG":
            # subsampling=0 (4:4:4): 既定の 4:2:0 は色差を 2x2 で間引くため、髪と
            # 白背景の境界で色が混ざり、フロントの de-fringe (c=src*a+255*(1-a) の
            # 逆算、canvasDraw.ts) の前提が崩れて暗い/彩色フリンジになる。packed
            # フレーム (右半分がマスク、R=G=B) にも余計な色差誤差が乗らなくなる。
            pil_image.save(buffer, format="JPEG", quality=quality, optimize=False, subsampling=0)
        else:
            pil_image.save(buffer, format="PNG", compress_level=0)
        return buffer.getvalue()

    def create_speech_session(
        self,
        text: str,
        audio_path: str,
        reading: str | None = None,
        fps: float = 30,
        base_t: float | None = None,
        idle_emotion_mode: str | None = None,
        emotion: str | None = None,
    ) -> SpeechSession:
        text = speech_text(text)
        reading = clean_speech_markup(reading)
        duration_ms = get_audio_duration_ms(audio_path)
        if FACE_REACT_AUDIO_ONLY_DEBUG:
            text = ""
            reading = None
            timeline = build_audio_only_timeline(duration_ms=duration_ms)
        else:
            timeline = build_viseme_timeline(text=text, duration_ms=duration_ms, reading=reading, fps=fps, emotion=emotion)
        if base_t is None:
            base_t = self.current_idle_time()
        idle_emotion_mode = valid_idle_emotion_mode(idle_emotion_mode)
        session_id = uuid.uuid4().hex
        head_motion, session_blink_cues = build_speech_head_motion(audio_path, seed=session_id)
        session = SpeechSession(
            session_id=session_id,
            text=text,
            audio_path=audio_path,
            reading=reading,
            duration_ms=duration_ms,
            timeline=timeline,
            fps=fps,
            base_t=base_t,
            idle_emotion_mode=idle_emotion_mode,
            head_motion=head_motion,
            blink_cues=session_blink_cues,
            pose_offset=speech_pose_offset(emotion, session_id, load_idle_motion_settings()),
        )
        self.sessions[session_id] = session
        return session

    def create_speech_session_from_audio_bytes(
        self,
        text: str,
        audio_bytes: bytes,
        suffix: str = ".wav",
        reading: str | None = None,
        fps: float = 30,
        base_t: float | None = None,
        idle_emotion_mode: str | None = None,
        emotion: str | None = None,
        action: str | None = None,
    ) -> SpeechSession:
        pending = getattr(self, "pending_face_action", None)
        self.pending_face_action = None  # 使っても期限切れでも1回で破棄
        if action is None and pending and time.monotonic() < pending[1]:
            action = pending[0]
        text = speech_text(text)
        reading = clean_speech_markup(reading)
        audio_bytes = trim_audio_leading_silence(audio_bytes, suffix)
        session_id = uuid.uuid4().hex
        session_path = self.session_dir / session_id
        session_path.mkdir(parents=True, exist_ok=True)
        audio_path = session_path / f"audio{suffix}"
        audio_path.write_bytes(audio_bytes)
        duration_ms = get_audio_duration_ms(str(audio_path))
        if FACE_REACT_AUDIO_ONLY_DEBUG:
            text = ""
            reading = None
            timeline = build_audio_only_timeline(duration_ms=duration_ms)
        else:
            timeline = build_viseme_timeline(text=text, duration_ms=duration_ms, reading=reading, fps=fps, emotion=emotion)
        if base_t is None:
            base_t = self.current_idle_time()
        idle_emotion_mode = valid_idle_emotion_mode(idle_emotion_mode)
        head_motion, session_blink_cues = build_speech_head_motion(str(audio_path), seed=session_id)
        session = SpeechSession(
            session_id=session_id,
            text=text,
            audio_path=str(audio_path),
            reading=reading,
            duration_ms=duration_ms,
            timeline=timeline,
            fps=fps,
            base_t=base_t,
            idle_emotion_mode=idle_emotion_mode,
            head_motion=head_motion,
            blink_cues=session_blink_cues,
            action=action,
            pose_offset=speech_pose_offset(emotion, session_id, load_idle_motion_settings()),
        )
        # 前の発話の action (ウインク等) が終わるまで次の発話を渡さない。フロントは受け取った
        # セッションを即再生し、その発話フレームが action を打ち切ってしまうため。
        # 呼び出し元は全て同期 (スレッドプール) なのでフレーム配信は止まらない。LLM+TTS の
        # 所要時間でたいてい消化済み (=待ち 0)。上限は固着防止。
        time.sleep(min(action_remaining_seconds(self), 5.0))
        self.sessions[session_id] = session
        return session

    def create_uploaded_speech_session(
        self,
        text: str,
        upload: UploadFile,
        reading: str | None = None,
        fps: float = 30,
        base_t: float | None = None,
        idle_emotion_mode: str | None = None,
        emotion: str | None = None,
    ) -> SpeechSession:
        text = speech_text(text)
        reading = clean_speech_markup(reading)
        session_id = uuid.uuid4().hex
        suffix = Path(upload.filename or "speech.wav").suffix or ".wav"
        session_path = self.session_dir / session_id
        session_path.mkdir(parents=True, exist_ok=True)
        audio_path = session_path / f"audio{suffix}"
        with audio_path.open("wb") as f:
            shutil.copyfileobj(upload.file, f)
        duration_ms = get_audio_duration_ms(str(audio_path))
        if FACE_REACT_AUDIO_ONLY_DEBUG:
            text = ""
            reading = None
            timeline = build_audio_only_timeline(duration_ms=duration_ms)
        else:
            timeline = build_viseme_timeline(text=text, duration_ms=duration_ms, reading=reading, fps=fps, emotion=emotion)
        if base_t is None:
            base_t = self.current_idle_time()
        idle_emotion_mode = valid_idle_emotion_mode(idle_emotion_mode)
        head_motion, session_blink_cues = build_speech_head_motion(str(audio_path), seed=session_id)
        session = SpeechSession(
            session_id=session_id,
            text=text,
            audio_path=str(audio_path),
            reading=reading,
            duration_ms=duration_ms,
            timeline=timeline,
            fps=fps,
            base_t=base_t,
            idle_emotion_mode=idle_emotion_mode,
            head_motion=head_motion,
            blink_cues=session_blink_cues,
            pose_offset=speech_pose_offset(emotion, session_id, load_idle_motion_settings()),
        )
        self.sessions[session_id] = session
        return session

    def synthesize_tts(self, request: ChatSpeakRequest) -> tuple[bytes, str, float]:
        # 22文字前後のチャンクに分割して合成し 40ms gap で繋ぐ (長文の読み安定化)。
        # 音声が欠けて見えるチャンクは missing 判定でさらに分割して再合成する。
        # 分割は読み正規化・空白除去を済ませたテキストで行う。空白込みで数えると
        # 実際は 22 文字以内の文が機械分割され、末尾に「〜」等の記号だけのチャンクが出る。
        text_for_split = tts_text_for_split(request.text)
        # Irodori は 1 回ごとに約 0.2 秒の固定費がかかり、長い文をそのまま読める。22 文字で切ると
        # 長い文が 2〜3 倍遅くなり、抑揚も途切れる。
        max_chars = 80 if self.tts_engine == "irodori" else 22
        chunks = [chunk.replace("。", "") for chunk in split_tts_text(text_for_split, max_chars=max_chars)]
        chunks = [chunk for chunk in chunks if has_pronounceable_text(chunk)]
        if not chunks:
            raise RuntimeError("Text is empty after removing emoji, punctuation, and spaces.")
        start = time.perf_counter()
        wav_chunks: list[bytes] = []
        for chunk in chunks:
            wav_chunks.extend(self.synthesize_tts_reliable_chunks(request, chunk))
        elapsed_ms = (time.perf_counter() - start) * 1000
        if len(wav_chunks) == 1:
            return wav_chunks[0], ".wav", elapsed_ms

        combined = AudioSegment.empty()
        gap = AudioSegment.silent(duration=40, frame_rate=32000)
        for index, wav_bytes in enumerate(wav_chunks):
            segment = AudioSegment.from_file(io.BytesIO(wav_bytes), format="wav")
            if index > 0:
                combined += gap
            combined += segment

        output = io.BytesIO()
        combined.export(output, format="wav")
        return output.getvalue(), ".wav", elapsed_ms

    def synthesize_tts_reliable_chunks(self, request: ChatSpeakRequest, text: str, depth: int = 0) -> list[bytes]:
        wav_bytes = self.synthesize_tts_chunk(request, text)
        # tts_audio_looks_missing は Style-Bert-VITS2 の話す速さが基準。ゆっくり話す Irodori では
        # 正しい音声の約 4 割を欠けとみなし、細切れに作り直してしまう。
        if self.tts_engine == "irodori" or depth >= 2 or len(text) <= 10 or not tts_audio_looks_missing(wav_bytes, text):
            return [wav_bytes]

        smaller_chunks = [
            chunk for chunk in split_tts_text(text, max_chars=max(8, len(text) // 2))
            if has_pronounceable_text(chunk)
        ]
        if len(smaller_chunks) <= 1:
            return [wav_bytes]

        result: list[bytes] = []
        for chunk in smaller_chunks:
            result.extend(self.synthesize_tts_reliable_chunks(request, chunk, depth + 1))
        return result

    def uses_style_bert_bridge(self) -> bool:
        bridge_port = os.environ.get("STYLE_BERT_BRIDGE_PORT", "5003")
        return (
            self.tts_engine.startswith("style_bert")
            or self.tts_base_url.rstrip("/").endswith(f":{bridge_port}")
        )

    def synthesize_tts_chunk(self, request: ChatSpeakRequest, text: str) -> bytes:
        payload = {
            "text": text,
            "character": request.character,
            "emotion": request.emotion,
            "text_language": request.text_language,
            "format": "wav",
            "stream": False,
            "top_k": 5,
            "batch_size": 1,
            "cut_method": "cut0",
            "max_cut_length": 1000,
            "parallel_infer": False,
            "save_temp": False,
        }
        if request.speed is not None:
            payload["speed"] = request.speed
        if request.tts_params and self.uses_style_bert_bridge():
            payload.update(request.tts_params)

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        http_request = urllib.request.Request(
            f"{self.tts_base_url}/tts",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=180) as response:
                audio_bytes = response.read()
                content_type = response.headers.get("Content-Type", "audio/wav").lower()
        except urllib.error.URLError as exc:
            raise RuntimeError(f"TTS API is not available at {self.tts_base_url}: {exc}") from exc

        if "mpeg" in content_type or "mp3" in content_type:
            raise RuntimeError("TTS API returned MP3, but WAV is required for chunk concatenation.")
        elif "ogg" in content_type:
            raise RuntimeError("TTS API returned OGG, but WAV is required for chunk concatenation.")
        return trim_tts_chunk_edges(audio_bytes)

    def generate_brain_reply(self, request: ChatCompleteSpeakRequest, viewer: dict | None = None) -> tuple[str, str, float]:
        """Call the brain's POST /api/chat and return (reply, model, elapsed_ms).

        The brain owns persona, emotion and memory. emotion/mode are kept in
        self.last_brain_emotion for the facial expression.

        viewer (optional): display_name / level / affinity of the viewer. When
        given, display_name becomes the speaker and the level info is attached.
        """
        speaker = "視聴者"
        payload: dict = {
            "message": request.text,
            "source": normalize_chat_source(request),
        }
        if viewer:
            speaker = viewer.get("display_name") or request.author_name or "視聴者"
            payload["viewer"] = {
                "display_name": viewer.get("display_name"),
                "level": viewer.get("level"),
                "affinity": viewer.get("affinity"),
                "comment_count": viewer.get("comment_count"),
                "name_registered": bool(viewer.get("name_registered")),
                "platform": request.platform,
                "user_id": request.user_id,
            }
        else:
            if request.author_name:
                speaker = request.author_name
            # Even without viewer_db, pass what we know so the brain can tell chat from speech.
            if request.author_name or request.user_id:
                payload["viewer"] = {
                    "display_name": request.author_name,
                    "platform": request.platform,
                    "user_id": request.user_id,
                    "name_registered": False,
                }
        payload["speaker"] = speaker
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        start = time.perf_counter()
        http_request = urllib.request.Request(
            f"{self.brain_base_url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=180) as response:
                response_body = response.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            error_body = compact_error_body(read_http_error_body(exc))
            append_log(f"brain endpoint=/api/chat error=HTTP {exc.code} {exc.reason}: {error_body}")
            raise RuntimeError(
                f"brain API error at {self.brain_base_url}: HTTP {exc.code} {exc.reason}: {error_body}"
            ) from exc
        except urllib.error.URLError as exc:
            append_log(f"brain endpoint=/api/chat error={exc}")
            raise RuntimeError(
                f"brain API is not available at {self.brain_base_url}: {exc}. "
                f"brain (port 8765) が起動しているか確認してください。"
            ) from exc
        elapsed_ms = (time.perf_counter() - start) * 1000

        try:
            data = json.loads(response_body)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"brain returned invalid JSON: {response_body[:300]}") from exc

        reply = (data.get("text") or "").strip()
        if not reply:
            raise RuntimeError("brain reply text is empty.")

        # Keep emotion / mode for the facial expression and TTS style.
        self.last_brain_emotion = {
            "emotion": data.get("emotion"),
            "display_emotion": data.get("display_emotion"),
            "mode": data.get("mode"),
            "internal_state": data.get("internal_state"),
            "input_polarity": data.get("input_polarity"),
            "updated_at": time.time(),
        }
        model = data.get("model") or "brain"
        return reply, f"brain:{model}", elapsed_ms

    def _remember_speech_pose(self, params: dict) -> None:
        """発話中に実際に描画した最終ポーズ (gaze 適用後) を覚えておく。

        idle 復帰時のブレンド起点 (blend_idle_from_speech) に使うため、姿勢に関わる
        キー (_BASE_POSE_KEYS) だけを保存する。口の開き (aaa/eee/woo 等のリップシンク
        パラメータ) は含めない -- idle 復帰後は口が閉じるのが正しい挙動で、口パクまで
        ブレンドすると発話終了直後の idle で最後の音素の形が一瞬残ってしまう。
        render_session_frame / session_frame_pose の両方 (apply_pointer_gaze 適用後)
        から毎フレーム呼ばれ、発話が終わった瞬間の「最後に描いた顔」を追跡し続ける。
        """
        self.last_speech_pose = {key: float(params.get(key, 0.0)) for key in _BASE_POSE_KEYS}
        self.last_speech_pose_at = time.monotonic()

    def blend_idle_from_speech(self, params: dict, blend_sec: float) -> dict:
        """発話直後なら、最後の発話ポーズから今の idle ポーズへ smoothstep で戻す。

        speech_pose_params() の live→ready ブレンド (発話開始側、SPEECH_POSE_BLEND_SECONDS)
        と対称の実装で、idle 復帰時のスナップを解消する。last_speech_pose が無い
        (直前に発話していない)、blend_sec<=0、または経過が blend_sec 以上ならブレンドせず
        params をそのまま返す (通常の idle は完全に現状維持)。経過が blend_sec を超えたら
        last_speech_pose を None に落とし、以後の呼び出しでの判定コストを消す。
        """
        if self.last_speech_pose is None or blend_sec <= 0:
            return params

        elapsed = time.monotonic() - self.last_speech_pose_at
        if elapsed >= blend_sec:
            self.last_speech_pose = None
            return params

        last = self.last_speech_pose
        alpha = smoothstep(elapsed / blend_sec)
        result = dict(params)

        rotation_keys = ("rotate_pitch", "rotate_yaw", "rotate_roll")
        if any(key in params for key in rotation_keys):
            blended_rotation = apply_quat_to_params(
                {}, quat_slerp(params_to_quat(last), params_to_quat(params), alpha)
            )
            for key in rotation_keys:
                if key in params:
                    result[key] = blended_rotation[key]

        for key in ("eyebrow", "smile", "blink", "pupil_x", "pupil_y"):
            if key in params:
                result[key] = last[key] + (float(params[key]) - last[key]) * alpha

        return result

    def render_session_frame(
        self,
        session_id: str,
        t: float,
        image_format: str,
        base_t: float | None = None,
        gaze_x: float = 0.0,
        gaze_y: float = 0.0,
        gaze_roll: float | None = None,
        pack_mask: bool = False,
        defer: bool = False,
    ):
        """(encoded, render_ms, encode_ms)。defer=True ならコルーチンを返す (render_encoded と同じ。
        テストは従来どおり bytes を受け取る)。"""
        session = self.sessions[session_id]
        t = sync_time_to_session_fps(t, session.fps)
        prepare_seconds = max(0.0, float(session.pose_prepare_ms) / 1000.0)
        speech_t = max(0.0, t - prepare_seconds)
        timeline_item = timeline_item_at_time(session.timeline, speech_t * 1000)
        use_idle_avatar_for_mouth = should_use_idle_avatar_for_viseme(timeline_item["viseme"])
        params = dict(timeline_item["params"])
        if t < prepare_seconds:
            use_idle_avatar_for_mouth = True
            params.update(IDLE_NORMAL_MOUTH_PARAMS)
        elif use_idle_avatar_for_mouth:
            params.update(IDLE_NORMAL_MOUTH_PARAMS)
        if base_t is None:
            base_t = session.base_t
        self.fire_speech_blink_cues(session, speech_t)
        motion = self.tick_idle_engine(speaking=True)
        action = current_action_params(self, session, speech_t)
        speech_pose_blend_sec = float(
            load_idle_motion_settings().get("speech_pose_blend_sec", SPEECH_POSE_BLEND_SECONDS)
        )
        if t < prepare_seconds:
            params.update(speech_prepare_pose_params(
                t=t,
                base_t=base_t,
                idle_emotion_mode=session.idle_emotion_mode,
                motion=motion,
                base_pose=blended_base_pose(self, session.idle_emotion_mode),
            ))
        else:
            params.update(speech_pose_params(
                t=speech_t,
                base_t=base_t,
                idle_emotion_mode=session.idle_emotion_mode,
                motion=motion,
                blend_sec=speech_pose_blend_sec,
                base_pose=blended_base_pose(self, session.idle_emotion_mode),
                duration=session.duration_ms / 1000.0,
                motion_scale=float(load_idle_motion_settings().get("speech_head_motion_scale", 1.0)),
                head_motion=sample_head_motion(session.head_motion, speech_t),
                ready_offset=session.pose_offset,
                pitch_up_limit_deg=float(load_idle_motion_settings().get("speech_pitch_up_limit_deg", 3.0)),
            ))
        params = apply_pointer_gaze(params, gaze_x=gaze_x, gaze_y=gaze_y, gaze_roll=gaze_roll)
        merge_action(params, action)
        # 発話終了直後の idle 復帰ブレンド (blend_idle_from_speech) の起点にするため、
        # 実際に描く直前のポーズを覚えておく。session_frame_pose 側にも同じ呼び出しが
        # あるので、どちらの経路が最後に呼ばれても last_speech_pose は最新の顔と一致する。
        self._remember_speech_pose(params)
        # NOTE (2026-07-25): 以前はここで roll を強制的に 0 にしていたが、それだと
        # live→ready ブレンド中の roll (idle エンジンの姿勢シフト/L2 由来) が毎フレーム
        # 潰れて遷移が壊れる。ready の roll (SPEECH_READY_ROTATE_ROLL) は常に 0 だが、
        # 頭部モーション (head_motion、音声 RMS エンベロープ駆動の頷き) の roll は
        # 発話中の声の強弱で動く。duration を渡しているので文末にかけて自動的に
        # 0 (ready) へ収束する。よってここでの強制 0 は不要かつ有害。
        start = time.perf_counter()
        image = self.render_array(
            ExpressionRequest(**params),
            use_lip_avatar=not use_idle_avatar_for_mouth,
            defer_download=defer and not self.hybrid_alpha_enabled,  # render_encoded と同じ理由
        )

        def blur(frame: np.ndarray) -> np.ndarray:
            if t >= prepare_seconds and not use_idle_avatar_for_mouth:
                return self.apply_speech_motion_blur(session_id, speech_t, frame)
            self.motion_blur_state.pop(session_id, None)
            return frame

        # 品質・PNG の RGBA 焼き込みは idle と共通 (発話フレームだけ品質を変えると見え方が変わる)。
        def post(frame: np.ndarray):
            return prepare_frame_encode(self, blur(frame), image_format, pack_mask)

        if defer:
            return finish_deferred_frame(image, post, start)
        image = blur(image)
        render_ms = (time.perf_counter() - start) * 1000
        encoded, encode_ms = prepare_frame_encode(self, image, image_format, pack_mask)()
        return encoded, render_ms, encode_ms

    def session_frame_pose(
        self,
        session_id: str,
        t: float,
        base_t: float | None = None,
        gaze_x: float = 0.0,
        gaze_y: float = 0.0,
        gaze_roll: float | None = None,
    ) -> dict[str, float]:
        # Head pose (degrees) for the matching speech frame -- mirrors the head-pose part of
        # render_session_frame (same speech_pose_params/speech_prepare_pose_params + blend_sec +
        # gaze; see 2028 comment) so the WebGL frontend can rotate the face normal map to track
        # the head. Mouth/lipsync params are irrelevant to pose and intentionally skipped.
        session = self.sessions[session_id]
        t = sync_time_to_session_fps(t, session.fps)
        prepare_seconds = max(0.0, float(session.pose_prepare_ms) / 1000.0)
        speech_t = max(0.0, t - prepare_seconds)
        if base_t is None:
            base_t = session.base_t
        self.fire_speech_blink_cues(session, speech_t)
        motion = self.tick_idle_engine(speaking=True)
        speech_pose_blend_sec = float(
            load_idle_motion_settings().get("speech_pose_blend_sec", SPEECH_POSE_BLEND_SECONDS)
        )
        pose: dict = {}
        if t < prepare_seconds:
            pose.update(speech_prepare_pose_params(
                t=t,
                base_t=base_t,
                idle_emotion_mode=session.idle_emotion_mode,
                motion=motion,
                base_pose=blended_base_pose(self, session.idle_emotion_mode),
            ))
        else:
            pose.update(speech_pose_params(
                t=speech_t,
                base_t=base_t,
                idle_emotion_mode=session.idle_emotion_mode,
                motion=motion,
                blend_sec=speech_pose_blend_sec,
                base_pose=blended_base_pose(self, session.idle_emotion_mode),
                duration=session.duration_ms / 1000.0,
                motion_scale=float(load_idle_motion_settings().get("speech_head_motion_scale", 1.0)),
                head_motion=sample_head_motion(session.head_motion, speech_t),
                ready_offset=session.pose_offset,
                pitch_up_limit_deg=float(load_idle_motion_settings().get("speech_pitch_up_limit_deg", 3.0)),
            ))
        pose = apply_pointer_gaze(pose, gaze_x=gaze_x, gaze_y=gaze_y, gaze_roll=gaze_roll)
        # render_session_frame と同じ理由で roll の強制 0 を撤去 (2026-07-25)。
        # ready の roll は常に 0 だが、頭部モーション (head_motion) の roll は
        # 発話中の声の強弱で動く (duration を渡しているので文末にかけて自動的に 0 へ収束する)。
        # render_session_frame と同期必須: idle 復帰ブレンドの起点をここでも更新する。
        self._remember_speech_pose(pose)
        return {
            "pitch": float(pose.get("rotate_pitch", 0.0)),
            "yaw": float(pose.get("rotate_yaw", 0.0)),
            "roll": float(pose.get("rotate_roll", 0.0)),
            "blink": float(pose.get("blink", 0.0)),
        }

    def fire_speech_blink_cues(self, session: SpeechSession, speech_t: float) -> None:
        """session.blink_cues を speech_t まで消化し、発火すべき cue があれば
        FaceIdleEngine.request_blink() を1回だけ呼ぶ (複数 cue が同時に消化されても
        瞬き自体は1回。不応期中で request が空振りしても cue の消化自体は進む)。
        """
        new_index, fired = consume_blink_cues(session.blink_cues, session.blink_cue_index, speech_t)
        session.blink_cue_index = new_index
        if fired > 0 and self.face_idle_engine is not None:
            self.face_idle_engine.request_blink()

    def tick_idle_engine(self, speaking: bool = False) -> dict:
        """FaceIdleEngine を実時間 dt で1tick進め、動的モーションデルタを返す。

        idle_eye_last_time と同じパターン (壁時計の前回呼び出しからの経過秒数) で
        dt を計算する。idle・speech 両方のレンダリング経路から呼ばれ、瞬目や
        注視の連続性を保つためエンジンインスタンスはサーバに1個だけ共有する。
        speaking=True は発話中の2経路 (render_session_frame / session_frame_pose) だけが
        渡す。発話中は自発瞬目頻度を speech_blink_rate_mult 倍にしたうえで、
        speech_blink_max_gap_s (上限ギャップ) で長い無瞬目区間の裾を切る
        (詳細は face_idle_engine.FaceIdleEngine._tick_blink 参照)。
        """
        if self.face_idle_engine is None:
            return dict(ZERO_ENGINE_MOTION)
        settings = load_idle_motion_settings()
        self.face_idle_engine.motion_scale = float(settings.get("motion_scale", 1.0))
        self.face_idle_engine.blink_rate_scale = float(settings.get("blink_rate_scale", 1.0))
        self.face_idle_engine.gaze_scale = float(settings.get("gaze_scale", 1.0))
        # 発話中かどうかは「この呼び出しが発話経路か」ではなく「直近に発話フレームを
        # 描いたか」で決める。複数タブ構成 (OBS タブ + 制御タブ) では idle フレームの
        # ポーリングが発話フレームと交互に来るので、呼び出し単位だと毎 tick ばたつく。
        now = time.perf_counter()
        if speaking:
            self.last_speech_tick_at = now
        self.face_idle_engine.speaking = now - self.last_speech_tick_at < SPEECH_ACTIVE_WINDOW_SECONDS
        self.face_idle_engine.speech_blink_rate_mult = float(settings.get("speech_blink_rate_mult", 0.5))
        self.face_idle_engine.speech_blink_max_gap_s = float(settings.get("speech_blink_max_gap_sec", 4.0))
        active = active_idle_emotion()
        self.face_idle_engine.set_emotion(active[0] if active else None)
        dt = now - self.idle_engine_last_time
        self.idle_engine_last_time = now
        motion = self.face_idle_engine.tick(dt)
        if current_action_params(self):
            # action (ウインク等) の再生中は瞬目を重ねない (瞬きが被ると両目つぶりに見える)。
            # エンジン内部の瞬目状態は触らず、表示に反映しないだけ。全描画経路がここを通る。
            motion = {**motion, "blink": 0.0}
        return motion

    def render_idle_normal_frame(
        self,
        t: float,
        image_format: str,
        gaze_x: float = 0.0,
        gaze_y: float = 0.0,
        gaze_roll: float | None = None,
        pack_mask: bool = False,
        defer: bool = False,
    ):
        motion = self.tick_idle_engine()
        params = apply_pointer_gaze(
            idle_normal_params(t, motion=motion, base_pose=blended_base_pose(self)),
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            gaze_roll=gaze_roll,
            replace_head_pose=True,
        )
        # 発話終了直後なら、最後の発話ポーズからここまで滑らかに戻す (開始側の
        # speech_pose_blend_sec と対称)。/idle/normal/params, /idle/normal/pose.json も
        # 同じ idle_return_blend_sec を使う必要があるので、変更時は3箇所同期すること。
        idle_return_blend_sec = float(
            load_idle_motion_settings().get("idle_return_blend_sec", IDLE_RETURN_BLEND_SECONDS)
        )
        params = self.blend_idle_from_speech(params, idle_return_blend_sec)
        merge_action(params, current_action_params(self))
        return self.render_encoded(
            ExpressionRequest(**params),
            image_format,
            pack_mask=pack_mask,
            defer=defer,
        )

    def apply_speech_motion_blur(self, session_id: str, t: float, image: np.ndarray) -> np.ndarray:
        previous = self.motion_blur_state.get(session_id)
        self.motion_blur_state[session_id] = (t, image)
        if previous is None:
            return image

        previous_t, previous_image = previous
        if t <= previous_t or previous_image.shape != image.shape:
            return image

        blended = image.astype(np.float32) * 0.72 + previous_image.astype(np.float32) * 0.28
        return np.clip(blended, 0, 255).astype(np.uint8)


def get_audio_duration_ms(audio_path: str) -> float:
    return len(AudioSegment.from_file(audio_path))


def build_speech_head_motion(audio_path: str, seed: str) -> tuple[dict | None, list[float]]:
    """発話音声から頭部モーション曲線 + 瞬目 cue を1回だけ事前計算する。

    エンベロープを1回計算して build_head_motion (SpeechSession.head_motion) と
    blink_cues (SpeechSession.blink_cues) の両方に使い回す。デコード失敗等で例外が
    出ても発話自体は止めたくないので、ここで揉み消して (None, []) を返す
    (呼び出し側は sample_head_motion(None, t) で頭部デルタ 0 として扱える=発話は止めない)。
    """
    try:
        env = audio_envelope(audio_path)
        return build_head_motion(env, seed=seed), compute_blink_cues(env, seed=seed)
    except Exception as exc:
        print(f"build_speech_head_motion: failed for {audio_path}: {exc}")
        return None, []


# session.blink_cues のうち speech_t からこの秒数以上遅れているものは発火させない
# (フレーム欠落・シークで大きく飛んだ場合に、古い cue で不自然な瞬きを起こさないため)。
SPEECH_BLINK_CUE_WINDOW_SECONDS = 0.25
# 発話フレームを最後に描いてからこの秒数以内は「発話中」とみなす (tick_idle_engine)。
# フレーム間隔 (~50ms) より十分長く、文と文の間の idle (~0.3s〜) では切れる長さ。
SPEECH_ACTIVE_WINDOW_SECONDS = 0.3

# 発話時に上を向く感情 / 下を向く感情 (Plutchik)。それ以外 (normal 等) は向きを付けない。
SPEECH_POSE_UP_EMOTIONS = {"joy", "trust", "anticipation", "surprise"}
SPEECH_POSE_DOWN_EMOTIONS = {"sadness", "anger", "fear", "disgust"}


def speech_pose_offset(emotion: str | None, seed: str, settings: dict) -> dict:
    """発話セッション 1 回ぶんの「規定ポーズへのオフセット」(度) を決める純関数。

    毎回同じ位置で喋らないよう、ネガティブ感情は少し下向き・ポジティブは少し上向きにし、
    さらに seed (session_id) 由来の小さなゆらぎを 3 軸に足す。rotate_pitch は正が下向き。
    speech_pose_params の ready_offset に渡す (ready ポーズにだけ足すので、発話開始/終了の
    ブレンドで滑らかに移動する)。
    """
    rng = random.Random(seed)

    def jitter(key: str) -> float:
        width = float(settings.get(key, 0.0))
        return rng.uniform(-width, width)

    direction = 1.0 if emotion in SPEECH_POSE_DOWN_EMOTIONS else -1.0 if emotion in SPEECH_POSE_UP_EMOTIONS else 0.0
    return {
        "rotate_pitch": direction * float(settings.get("speech_emotion_pitch_deg", 0.0))
        + jitter("speech_pose_jitter_pitch_deg"),
        "rotate_yaw": jitter("speech_pose_jitter_yaw_deg"),
        "rotate_roll": jitter("speech_pose_jitter_roll_deg"),
    }


def consume_blink_cues(
    cues: list[float], index: int, speech_t: float, window: float = SPEECH_BLINK_CUE_WINDOW_SECONDS
) -> tuple[int, int]:
    """SpeechSession.blink_cues を speech_t まで消化する純関数。

    cues[index] <= speech_t の間 index を進め、(新しい index, 発火すべき数) を返す。
    「発火すべき数」は speech_t との差が window 以内の cue だけを数える (window を
    超えて遅れた cue は index だけ進めて捨てる)。
    """
    fired = 0
    while index < len(cues) and cues[index] <= speech_t:
        if speech_t - cues[index] <= window:
            fired += 1
        index += 1
    return index, fired


# 参照ゼロの死蔵 2026-08-26 コメント化、安定後に削除 (呼び出し元なし)
# def compress_long_silences(audio_bytes: bytes, suffix: str) -> bytes:
#     if not TTS_COMPRESS_SILENCE or suffix.lower() != ".wav":
#         return audio_bytes
#
#     try:
#         audio = AudioSegment.from_file(io.BytesIO(audio_bytes), format="wav")
#     except Exception:
#         return audio_bytes
#
#     if len(audio) < TTS_MIN_SILENCE_MS * 2 or audio.dBFS == float("-inf"):
#         return audio_bytes
#
#     silence_thresh = max(audio.dBFS - 16, -45)
#     ranges = silence.detect_silence(
#         audio,
#         min_silence_len=TTS_MIN_SILENCE_MS,
#         silence_thresh=silence_thresh,
#         seek_step=10,
#     )
#     if not ranges:
#         return audio_bytes
#
#     pieces = []
#     cursor = 0
#     changed = False
#     for start_ms, end_ms in ranges:
#         start_ms = max(start_ms, cursor)
#         if start_ms > cursor:
#             pieces.append(audio[cursor:start_ms])
#
#         original_silence_ms = max(0, end_ms - start_ms)
#         if start_ms <= 10:
#             keep_ms = TTS_KEEP_HEAD_SILENCE_MS
#         elif end_ms >= len(audio) - 10:
#             keep_ms = TTS_KEEP_TAIL_SILENCE_MS
#         else:
#             keep_ms = TTS_KEEP_MID_SILENCE_MS
#
#         keep_ms = min(original_silence_ms, keep_ms)
#         if keep_ms < original_silence_ms:
#             changed = True
#         if keep_ms > 0:
#             pieces.append(AudioSegment.silent(duration=keep_ms, frame_rate=audio.frame_rate))
#         cursor = end_ms
#
#     if cursor < len(audio):
#         pieces.append(audio[cursor:])
#     if not changed or not pieces:
#         return audio_bytes
#
#     processed = pieces[0]
#     for piece in pieces[1:]:
#         processed += piece
#
#     output = io.BytesIO()
#     processed.export(output, format="wav")
#     return output.getvalue()


def trim_tts_chunk_edges(audio_bytes: bytes) -> bytes:
    return trim_audio_leading_silence(audio_bytes, ".wav")


def trim_audio_leading_silence(audio_bytes: bytes, suffix: str) -> bytes:
    if suffix.lower() != ".wav":
        return audio_bytes
    try:
        audio = AudioSegment.from_file(io.BytesIO(audio_bytes), format="wav")
    except Exception:
        return audio_bytes
    if len(audio) < 500 or audio.dBFS == float("-inf"):
        return audio_bytes

    silence_thresh = max(audio.dBFS - 16, -45)
    ranges = silence.detect_nonsilent(
        audio,
        min_silence_len=120,
        silence_thresh=silence_thresh,
        seek_step=10,
    )
    if not ranges:
        return audio_bytes

    start_ms = max(0, ranges[0][0] - 60)
    if start_ms <= 10:
        return audio_bytes

    output = io.BytesIO()
    audio[start_ms:].export(output, format="wav")
    return output.getvalue()


def tts_audio_looks_missing(audio_bytes: bytes, text: str) -> bool:
    try:
        audio = AudioSegment.from_file(io.BytesIO(audio_bytes), format="wav")
    except Exception:
        return False
    if len(audio) < 1200 or audio.dBFS == float("-inf"):
        return True

    silence_thresh = max(audio.dBFS - 16, -45)
    ranges = silence.detect_silence(
        audio,
        min_silence_len=180,
        silence_thresh=silence_thresh,
        seek_step=10,
    )
    silent_ms = sum(end_ms - start_ms for start_ms, end_ms in ranges)
    mid_silent_ms = silent_ms
    if ranges and ranges[0][0] == 0:
        mid_silent_ms -= ranges[0][1]
    if ranges and ranges[-1][1] >= len(audio) - 10:
        mid_silent_ms -= len(audio) - ranges[-1][0]

    expected_max_ms = max(1800, len(text) * 260)
    return (mid_silent_ms > 900 and mid_silent_ms / len(audio) > 0.35) or len(audio) > expected_max_ms


def session_payload(session: SpeechSession) -> dict:
    return {
        "session_id": session.session_id,
        "text": session.text,
        "reading": session.reading,
        "audio_path": session.audio_path,
        "duration_ms": round(session.duration_ms, 2),
        "fps": session.fps,
        "base_t": session.base_t,
        "idle_emotion_mode": session.idle_emotion_mode,
        "pose_prepare_ms": round(session.pose_prepare_ms, 2),
        "timeline": session.timeline,
        "action": session.action,
        "audio_url": f"/speech/audio/{session.session_id}",
        "frame_jpg_url": f"/speech/frame/{session.session_id}.jpg?t=0.0",
        "frame_png_url": f"/speech/frame/{session.session_id}.png?t=0.0",
    }


def create_app(
    character: FaceCharacter,
    crop_factor: float = 2.0,
    use_tensorrt_hybrid: bool = False,
    tensorrt_engine_dir: str | None = None,
    startup_face: Path | None = None,
) -> FastAPI:
    # Everything character-specific comes from the FaceCharacter (character.yaml):
    # the portrait, the reserved /name list, and the TTS model + emotion styles.
    set_character_for_viewer_names(character)
    configure_emotion_tts_style(character.voice_model, character.style_map, character.speaker_id)
    server_options = dict(
        crop_factor=crop_factor,
        use_tensorrt_hybrid=use_tensorrt_hybrid,
        tensorrt_engine_dir=tensorrt_engine_dir,
    )
    preferred_face = startup_face or saved_avatar_for(character.image)
    server = None
    if preferred_face:
        try:
            server = ChatbotPortraitServer(avatar_path=str(preferred_face), **server_options)
            print(f"Using the face image {preferred_face}")
        except Exception as exc:
            print(f"Could not use the face image {preferred_face}: {exc}. Using {character.image}")
    if server is None:
        server = ChatbotPortraitServer(avatar_path=str(character.image), **server_options)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        server.inferencer.render_chatbot_expression()
        server.inferencer.render_chatbot_expression(smile=0.8, blink=1.0, aaa=8, eyebrow=2)
        yield

    app = FastAPI(title="AdvancedLivePortrait Chatbot API", lifespan=lifespan)

    def timing_headers(render_ms: float, encode_ms: float, payload_size: int, endpoint_ms: float | None = None) -> dict[str, str]:
        total_ms = endpoint_ms if endpoint_ms is not None else render_ms + encode_ms
        return {
            "X-Render-Time-Ms": f"{render_ms:.2f}",
            "X-Encode-Time-Ms": f"{encode_ms:.2f}",
            "X-Server-Total-Time-Ms": f"{total_ms:.2f}",
            "X-Server-Overhead-Time-Ms": f"{max(0.0, total_ms - render_ms - encode_ms):.2f}",
            "X-Response-Bytes": str(payload_size),
        }

    def image_response(
        route: str,
        content: bytes,
        media_type: str,
        image_format: str,
        render_ms: float,
        encode_ms: float,
        started_at: float,
    ) -> Response:
        endpoint_ms = (time.perf_counter() - started_at) * 1000
        server.perf.record(route, image_format, render_ms, encode_ms, endpoint_ms, len(content))
        return Response(
            content=content,
            media_type=media_type,
            headers=timing_headers(render_ms, encode_ms, len(content), endpoint_ms),
        )

    @app.get("/health")
    async def health():
        return {
            "ok": True,
            "avatar_path": server.avatar_path,
            "lip_avatar_path": server.lip_avatar_path,
            "lip_image_enabled": server.lip_image_enabled,
            "lip_image_error": server.lip_image_error,
            "crop_factor": server.crop_factor,
            "device": server.inferencer.device,
            "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "use_tensorrt_hybrid": server.inferencer.tensorrt_hybrid is not None,
            "tensorrt_engine_dir": server.inferencer.tensorrt_engine_dir,
            "gaze_supported": True,
            "gaze_query": "gaze_x/gaze_y/gaze_roll",
            "enable_image_restoration": server.image_restoration_mode != "off",
            "image_restoration_mode": server.image_restoration_mode,
            "birefnet_enabled": server.matting_active(),
            "birefnet_state": server.birefnet_state(),
            "birefnet_error": server.birefnet_error,
            "birefnet_device": server.matting.device if server.matting else None,
            "birefnet_model": server.matting.model_id if server.matting else None,
        }

    @app.get("/debug/birefnet")
    async def get_birefnet_settings():
        if server.matting is None:
            return {
                "initialized": False,
                "enabled": False,
                "state": server.birefnet_state(),
                "error": server.birefnet_error,
            }
        stats = (
            server.matting_worker.stats()
            if server.matting_worker is not None
            else server.matting.stats()
        )
        return {
            "initialized": True,
            "state": server.birefnet_state(),
            "async": server.matting_worker is not None,
            "reuse_frames": server.mask_reuse_frames,
            **stats,
        }

    def cuda_graph_status() -> dict:
        graph = server.inferencer.cuda_graph
        return {"enabled": server.inferencer.use_cuda_graph, **(graph.status() if graph else {"captured": False})}

    @app.get("/debug/cuda_graph")
    async def get_cuda_graph():
        return cuda_graph_status()

    @app.put("/debug/cuda_graph")
    async def set_cuda_graph(settings: CudaGraphSettings):
        # メモリ内だけの切替 (A/B 計測・即時の切り戻し用)。撮影に失敗した後に有効化したら撮り直す。
        graph = server.inferencer.cuda_graph
        if settings.enabled and graph is not None and graph.failed:
            server.inferencer.cuda_graph = None
        server.inferencer.use_cuda_graph = settings.enabled
        return cuda_graph_status()

    @app.put("/debug/birefnet")
    async def set_birefnet_settings(settings: BiRefNetSettings):
        server.set_birefnet(settings.enabled)
        BIREFNET_CHOICE_PATH.parent.mkdir(parents=True, exist_ok=True)
        BIREFNET_CHOICE_PATH.write_text(json.dumps({"enabled": settings.enabled}), encoding="utf-8")
        if settings.reuse_frames is not None:
            server.mask_reuse_frames = max(1, settings.reuse_frames)
            server.invalidate_mask_cache()
        return await get_birefnet_settings()

    def hybrid_alpha_source(psi) -> str | None:
        if getattr(psi, "src_alpha", None) is None:
            return None
        return "png" if getattr(psi, "src_alpha_from_png", False) else "birefnet"

    def hybrid_alpha_status() -> dict:
        return {
            "enabled": server.hybrid_alpha_enabled,
            "seedfill": hybrid_alpha._seedfill_enabled(),
            "matting_ready": server.matting is not None,
            "idle_psi_ready": getattr(server.idle_psi, "src_alpha", None) is not None,
            "lip_psi_ready": getattr(server.lip_psi, "src_alpha", None) is not None,
            "idle_alpha_source": hybrid_alpha_source(server.idle_psi),
            "lip_alpha_source": hybrid_alpha_source(server.lip_psi),
            "idle_seeds": len(getattr(server.idle_psi, "bg_seeds", []) or []),
            "lip_seeds": len(getattr(server.lip_psi, "bg_seeds", []) or []),
            "u2netp": server.u2netp_enabled,
            "u2netp_stats": server.u2netp.stats() if server.u2netp is not None else None,
        }

    @app.get("/debug/hybrid_alpha")
    async def get_hybrid_alpha_settings():
        return hybrid_alpha_status()

    @app.put("/debug/hybrid_alpha")
    async def set_hybrid_alpha_settings(settings: HybridAlphaSettings):
        if settings.enabled and server.matting is None:
            # BiRefNet 無しでも、両アバターの手作業切り抜き PNG から α が取れるなら
            # 動かせる (compute_src_alpha 参照)。それも無ければ従来通り 409。
            hybrid_png_covers_both = (
                hybrid_alpha.load_avatar_alpha(server.avatar_path) is not None
                and hybrid_alpha.load_avatar_alpha(server.lip_avatar_path) is not None
            )
            if not hybrid_png_covers_both:
                raise HTTPException(
                    status_code=409,
                    detail=(
                        "BiRefNet matting not initialized (start server with BIREFNET_ENABLED=1) "
                        "and avatar PNGs have no usable alpha."
                    ),
                )
        server.hybrid_alpha_enabled = settings.enabled
        if settings.seedfill is not None:
            # hybrid_alpha は毎回 env を読むので、書き換えれば次のフレームから効く。
            os.environ["HYBRID_ALPHA_SEEDFILL"] = "1" if settings.seedfill else "0"
        if settings.enabled:
            # OFF から戻すとき/初回未計算のときのため、その場でソースアルファを補う。
            server._compute_hybrid_src_alpha(server.idle_psi, server.avatar_path)
            server._compute_hybrid_src_alpha(server.lip_psi, server.lip_avatar_path)
        if settings.u2netp is not None:
            if settings.u2netp and server.u2netp is None:
                raise HTTPException(
                    status_code=409,
                    detail="u2netp matting not initialized (start server with U2NETP_MATTING=1).",
                )
            server.u2netp_enabled = settings.u2netp
            if server.u2netp is not None:
                server.u2netp.enabled = settings.u2netp
        return hybrid_alpha_status()

    @app.post("/face/action")
    async def request_face_action(req: FaceActionRequest):
        """顔アクション (face_actions) を外部から要求する。

        after_speech: 次の発話の action として予約 (20秒で失効)。
        now: 発話中・別 action 再生中は鳴らさず played=False、そうでなければ即再生。
        """
        if req.name not in FACE_ACTIONS:
            raise HTTPException(status_code=400, detail=f"unknown action: {req.name}")
        now = time.monotonic()
        if req.timing == "after_speech":
            server.pending_face_action = (req.name, now + 20.0)
            print(f"[face_action] queued {req.name}")
            return {"ok": True, "queued": True}
        if now - server.last_speech_frame_at < 1.0 or action_remaining_seconds(server) > 0:
            print(f"[face_action] skipped {req.name} (speaking or busy)")
            return {"ok": True, "played": False}
        server.last_action = (req.name, 0.0, now)
        print(f"[face_action] played {req.name}")
        return {"ok": True, "played": True}

    @app.post("/debug/client_fps")
    async def set_client_fps(report: ClientFpsReport):
        server.client_fps = {
            "face_fps": round(report.face_fps, 1),
            "canvas_fps": round(report.canvas_fps, 1) if report.canvas_fps is not None else None,
            "label": report.label,
            "updated_at": time.time(),
        }
        return {"ok": True}

    @app.get("/debug/client_fps")
    async def get_client_fps():
        """最後に報告された実 fps。age_sec で鮮度が分かる (報告は2秒間隔)。"""
        payload = server.client_fps
        if not payload:
            return {"reported": False}
        return {
            "reported": True,
            **payload,
            "age_sec": round(time.time() - payload["updated_at"], 1),
        }

    @app.get("/debug/image_restoration")
    async def get_image_restoration_settings():
        return {
            "enabled": server.image_restoration_mode != "off",
            "mode": server.image_restoration_mode,
        }

    @app.put("/debug/image_restoration")
    async def set_image_restoration_settings(settings: ImageRestorationSettings):
        if settings.mode is not None:
            mode = settings.mode
        else:
            mode = "full" if settings.enabled else "off"
        if mode not in {"off", "full", "face"}:
            raise HTTPException(status_code=400, detail="mode must be off, full, or face")
        server.image_restoration_mode = mode
        return {
            "enabled": server.image_restoration_mode != "off",
            "mode": server.image_restoration_mode,
        }

    def save_lip_image_choice(enabled: bool) -> None:
        LIP_IMAGE_CHOICE_PATH.parent.mkdir(parents=True, exist_ok=True)
        LIP_IMAGE_CHOICE_PATH.write_text(json.dumps({"enabled": enabled}), encoding="utf-8")

    @app.put("/debug/lip_image")
    async def set_lip_image(settings: LipImageSettings):
        try:
            server.set_lip_image(settings.enabled)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"could not use the lip image: {exc}") from exc
        save_lip_image_choice(settings.enabled)
        return {"enabled": server.lip_image_enabled, "lip_avatar_path": server.lip_avatar_path}

    @app.post("/debug/lip_image_file")
    async def load_lip_image(image: UploadFile = File(...)):
        data = await image.read()
        try:
            resources = server.load_lip_image(data, image.filename or "")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        remember_avatar(default_lip_image(), resources["lip_avatar_path"], LIP_CURRENT_PATH)
        save_lip_image_choice(True)
        return {"ok": True, **resources}

    @app.get("/debug/crop_factor")
    async def get_crop_factor_settings():
        return {
            "crop_factor": server.crop_factor,
        }

    @app.put("/debug/crop_factor")
    async def set_crop_factor_settings(settings: CropFactorSettings):
        server.set_crop_factor(settings.crop_factor)
        return {
            "crop_factor": server.crop_factor,
        }

    @app.get("/debug/face_motion")
    async def get_face_motion():
        return server.last_face_motion

    @app.post("/debug/reload_idle_avatar")
    async def reload_idle_avatar():
        server.reload_idle_avatar()
        return {
            "ok": True,
            "avatar_path": server.avatar_path,
            "crop_factor": server.crop_factor,
        }

    @app.get("/debug/idle_motion_settings")
    async def get_idle_motion_settings():
        return {
            "ok": True,
            "settings": load_idle_motion_settings(),
            "path": str(IDLE_MOTION_SETTINGS_PATH),
        }

    @app.get("/debug/idle_emotion_override")
    async def get_idle_emotion_override():
        return {
            "ok": True,
            "mode": IDLE_EMOTION_OVERRIDE,
            "options": ["auto", "idle_normal", *[f"idle_{emotion}" for emotion in EMOTION_IDLE_PROFILES]],
        }

    @app.put("/debug/idle_emotion_override")
    async def set_idle_emotion_override(settings: IdleEmotionOverrideSettings):
        global IDLE_EMOTION_OVERRIDE
        allowed = {"auto", "idle_normal", *[f"idle_{emotion}" for emotion in EMOTION_IDLE_PROFILES]}
        if settings.mode not in allowed:
            raise HTTPException(status_code=400, detail=f"mode must be one of: {', '.join(sorted(allowed))}")
        IDLE_EMOTION_OVERRIDE = settings.mode
        return {
            "ok": True,
            "mode": IDLE_EMOTION_OVERRIDE,
            "options": ["auto", "idle_normal", *[f"idle_{emotion}" for emotion in EMOTION_IDLE_PROFILES]],
        }

    @app.put("/debug/idle_motion_settings")
    async def set_idle_motion_settings(settings: IdleMotionSettings):
        return {
            "ok": True,
            "settings": save_idle_motion_settings(settings.settings),
            "path": str(IDLE_MOTION_SETTINGS_PATH),
        }

    @app.put("/debug/idle_avatar")
    async def set_idle_avatar(settings: IdleAvatarSettings):
        try:
            resources = server.set_idle_avatar(settings.avatar_path)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"Idle avatar file not found: {exc}") from exc
        return {
            "ok": True,
            **resources,
        }

    @app.post("/debug/avatar_image")
    async def load_avatar_image(image: UploadFile = File(...)):
        data = await image.read()
        try:
            resources = server.load_avatar_image(data, image.filename or "")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            # e.g. no face found in the image; the previous face stays loaded.
            raise HTTPException(status_code=422, detail=f"could not use this image as a face: {exc}") from exc
        remember_avatar(character.image, resources["avatar_path"])
        return {
            "ok": True,
            **resources,
        }

    @app.get("/perf/stats")
    async def perf_stats():
        return server.perf.snapshot()

    @app.post("/perf/reset")
    async def perf_reset():
        server.perf.clear()
        return {"ok": True}

    @app.get("/tts/dictionary")
    async def get_tts_dictionary():
        return tts_reading_dictionary_payload()

    @app.put("/tts/dictionary")
    async def put_tts_dictionary(request: TtsDictionaryRequest):
        return save_tts_reading_dictionary(request.entries)

    @app.get("/tts/dictionary/suggestions")
    async def get_tts_dictionary_suggestions():
        return {"suggestions": load_tts_reading_suggestions()}

    @app.post("/tts/dictionary/suggestions/resolve")
    async def resolve_tts_dictionary_suggestion(request: TtsDictionarySuggestionResolveRequest):
        if request.action not in ("approve", "reject"):
            raise HTTPException(status_code=400, detail="action must be 'approve' or 'reject'")
        try:
            suggestions = resolve_tts_reading_suggestion(request.word, request.reading, request.action)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"suggestions": suggestions}

    # ─── 視聴者情報ブラウザ (設定画面): viewers.db の表示・編集 ───
    @app.get("/viewers")
    async def get_viewers():
        if viewer_db is None:
            raise HTTPException(status_code=503, detail="viewer_db is not available")
        return {"viewers": viewer_db.list_viewers()}

    @app.put("/viewers/{platform}/{user_id}")
    async def put_viewer(platform: str, user_id: str, request: ViewerUpdateRequest):
        if viewer_db is None:
            raise HTTPException(status_code=503, detail="viewer_db is not available")
        viewer = viewer_db.update_viewer(
            platform, user_id,
            display_name=request.display_name,
            name_registered=request.name_registered,
        )
        if viewer is None:
            raise HTTPException(status_code=404, detail=f"viewer not found: {platform}/{user_id}")
        return {"viewer": viewer}

    @app.delete("/viewers/{platform}/{user_id}")
    async def delete_viewer(platform: str, user_id: str):
        if viewer_db is None:
            raise HTTPException(status_code=503, detail="viewer_db is not available")
        if not viewer_db.delete_viewer(platform, user_id):
            raise HTTPException(status_code=404, detail=f"viewer not found: {platform}/{user_id}")
        return {"deleted": True}

    @app.get("/prohibited_terms/dictionary")
    async def get_prohibited_terms_dictionary():
        return prohibited_terms_dictionary_payload()

    @app.put("/prohibited_terms/dictionary")
    async def put_prohibited_terms_dictionary(request: ProhibitedTermsDictionaryRequest):
        return save_prohibited_terms_dictionary(request.terms)

    # lip=true: 発話中と同じ lip avatar で描く。既定の idle avatar だと口形プレビューが実際の発話と別物になる。
    @app.post("/expression.png")
    async def expression_png(request: ExpressionRequest, lip: bool = False):
        started_at = time.perf_counter()
        png, render_ms, encode_ms = server.render_encoded(request, "PNG", use_lip_avatar=lip)
        return image_response("expression.png", png, "image/png", "PNG", render_ms, encode_ms, started_at)

    @app.post("/expression.jpg")
    async def expression_jpg(request: ExpressionRequest, lip: bool = False):
        started_at = time.perf_counter()
        jpg, render_ms, encode_ms = server.render_encoded(request, "JPEG", use_lip_avatar=lip)
        return image_response("expression.jpg", jpg, "image/jpeg", "JPEG", render_ms, encode_ms, started_at)

    @app.get("/speech/viseme_presets")
    async def speech_viseme_presets():
        return {
            "visemes": VISEME_PRESETS,
            "emotions": VISEME_PRESETS_BY_EMOTION,
            "limits": LIPSYNC_PARAM_LIMITS,
            "order": VISEME_ORDER,
            "path": str(VISEME_PRESETS_PATH),
        }

    @app.put("/speech/viseme_presets")
    async def update_speech_viseme_presets(settings: VisemePresetSettings):
        presets = normalize_viseme_presets(settings.visemes)
        VISEME_PRESETS.update(presets)
        VISEME_PRESETS_BY_EMOTION.clear()
        for emotion in PLUTCHIK_EMOTIONS:
            table = settings.emotions.get(emotion)
            if table:
                VISEME_PRESETS_BY_EMOTION[emotion] = normalize_viseme_presets(table, fallback=VISEME_PRESETS)
        save_viseme_presets(VISEME_PRESETS, VISEME_PRESETS_BY_EMOTION)
        return {
            "visemes": VISEME_PRESETS,
            "emotions": VISEME_PRESETS_BY_EMOTION,
            "limits": LIPSYNC_PARAM_LIMITS,
            "order": VISEME_ORDER,
            "path": str(VISEME_PRESETS_PATH),
        }

    @app.get("/idle/normal/params")
    async def idle_normal_params_endpoint(
        t: float = Query(0, ge=0),
        gaze_x: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_y: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_roll: float | None = Query(None, ge=-20.0, le=20.0),
    ):
        # 画像 (/idle/normal/frame.jpg 等) と同じ server.tick_idle_engine() 経路を通すことで、
        # params の瞳/頭部モーションが実際に描画される画像と食い違わないようにする。
        motion = server.tick_idle_engine()
        params = apply_pointer_gaze(
            idle_normal_params(t, motion=motion, base_pose=blended_base_pose(server)),
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            gaze_roll=gaze_roll,
            replace_head_pose=True,
        )
        # render_idle_normal_frame と同じ idle_return_blend_sec で発話終了直後のブレンドを
        # 適用する (3経路同期、render_idle_normal_frame のコメント参照)。
        idle_return_blend_sec = float(
            load_idle_motion_settings().get("idle_return_blend_sec", IDLE_RETURN_BLEND_SECONDS)
        )
        params = server.blend_idle_from_speech(params, idle_return_blend_sec)
        merge_action(params, current_action_params(server))
        return {
            "motion": idle_motion_name(),
            "t": t,
            "params": params,
        }

    @app.get("/idle/normal/frame.jpg")
    async def idle_normal_frame_jpg(
        t: float = Query(0, ge=0),
        gaze_x: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_y: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_roll: float | None = Query(None, ge=-20.0, le=20.0),
        mask: int = Query(0, ge=0, le=1),
    ):
        started_at = time.perf_counter()
        # 起動だけ同期で行い、GPU 待ちとエンコードの間はループを空ける (finish_deferred_frame)。
        jpg, render_ms, encode_ms = await server.render_idle_normal_frame(
            t, "JPEG", gaze_x=gaze_x, gaze_y=gaze_y, gaze_roll=gaze_roll, pack_mask=bool(mask), defer=True
        )
        route = "idle.normal.jpg+mask" if mask else "idle.normal.jpg"
        return image_response(route, jpg, "image/jpeg", "JPEG", render_ms, encode_ms, started_at)

    @app.get("/idle/normal/frame.png")
    async def idle_normal_frame_png(
        t: float = Query(0, ge=0),
        gaze_x: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_y: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_roll: float | None = Query(None, ge=-20.0, le=20.0),
        mask: int = Query(0, ge=0, le=1),
    ):
        # PNG 側にも mask を通す。無いとフロントが可逆フレームに切り替えた瞬間に
        # サーバマスクが落ち、白キーへのフォールバックで襟が中抜けする。
        started_at = time.perf_counter()
        png, render_ms, encode_ms = await server.render_idle_normal_frame(
            t, "PNG", gaze_x=gaze_x, gaze_y=gaze_y, gaze_roll=gaze_roll, pack_mask=bool(mask), defer=True
        )
        # mask=1 の PNG は prepare_frame_encode 内で composite_frame_with_alpha (RGBA 直焼き込み)
        # に分岐するので、packed 経路 (JPEG) と見分けられるよう route 名を分ける。
        route = "idle.normal.png+rgba" if mask else "idle.normal.png"
        return image_response(route, png, "image/png", "PNG", render_ms, encode_ms, started_at)

    @app.get("/idle/frame.jpg")
    async def idle_frame_jpg(
        t: float = Query(0, ge=0),
        gaze_x: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_y: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_roll: float | None = Query(None, ge=-20.0, le=20.0),
        mask: int = Query(0, ge=0, le=1),
    ):
        started_at = time.perf_counter()
        # 起動だけ同期で行い、GPU 待ちとエンコードの間はループを空ける (finish_deferred_frame)。
        jpg, render_ms, encode_ms = await server.render_idle_normal_frame(
            t, "JPEG", gaze_x=gaze_x, gaze_y=gaze_y, gaze_roll=gaze_roll, pack_mask=bool(mask), defer=True
        )
        route = "idle.jpg+mask" if mask else "idle.jpg"
        return image_response(route, jpg, "image/jpeg", "JPEG", render_ms, encode_ms, started_at)

    @app.get("/idle/normal/pose.json")
    async def idle_normal_pose(
        t: float = Query(0, ge=0),
        gaze_x: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_y: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_roll: float | None = Query(None, ge=-20.0, le=20.0),
    ):
        # Head pose (degrees) used to render the matching idle frame, so the WebGL frontend
        # can rotate the face normal map to track the head orientation. Uses the same param
        # builders (and the same tick_idle_engine() call) as render_idle_normal_frame, so the
        # pose matches the frame for the same t.
        motion = server.tick_idle_engine()
        params = apply_pointer_gaze(
            idle_normal_params(t, motion=motion, base_pose=blended_base_pose(server)),
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            gaze_roll=gaze_roll,
            replace_head_pose=True,
        )
        # render_idle_normal_frame と同じ idle_return_blend_sec で発話終了直後のブレンドを
        # 適用する (3経路同期、render_idle_normal_frame のコメント参照)。
        idle_return_blend_sec = float(
            load_idle_motion_settings().get("idle_return_blend_sec", IDLE_RETURN_BLEND_SECONDS)
        )
        params = server.blend_idle_from_speech(params, idle_return_blend_sec)
        return {
            "pitch": float(params.get("rotate_pitch", 0.0)),
            "yaw": float(params.get("rotate_yaw", 0.0)),
            "roll": float(params.get("rotate_roll", 0.0)),
        }

    @app.post("/speech/session")
    async def speech_session(request: SpeechSessionRequest):
        text = speech_text(request.text)
        if not text:
            raise HTTPException(status_code=400, detail="Text is empty after removing emoji.")
        session = server.create_speech_session(
            text=text,
            audio_path=request.audio_path,
            reading=request.reading,
            fps=request.fps,
            base_t=request.base_t,
            idle_emotion_mode=request.idle_emotion_mode,
        )
        return session_payload(session)

    @app.post("/speech/upload")
    async def speech_upload(
        text: str = Form(...),
        reading: str | None = Form(None),
        fps: float = Form(30, gt=0),
        base_t: float | None = Form(None),
        audio: UploadFile = File(...),
    ):
        text = speech_text(text)
        if not text:
            raise HTTPException(status_code=400, detail="Text is empty after removing emoji.")
        session = server.create_uploaded_speech_session(
            text=text,
            upload=audio,
            reading=reading,
            fps=fps,
            base_t=base_t,
            idle_emotion_mode=IDLE_EMOTION_OVERRIDE,
        )
        return session_payload(session)

    @app.post("/chat/speak")
    def chat_speak(request: ChatSpeakRequest):
        clean_text = speech_text(request.text)
        if not clean_text:
            raise HTTPException(status_code=400, detail="Text is empty after removing emoji.")
        prohibited_term = find_prohibited_term(request.text)
        if prohibited_term:
            tts_request, clean_text = build_tts_request_for_turn(request, PROHIBITED_TERMS_REPLY)
        else:
            tts_request, clean_text = build_tts_request_for_turn(
                request,
                request.text,
                server.last_brain_emotion,
            )
        try:
            audio_bytes, suffix, tts_elapsed_ms = server.synthesize_tts(tts_request)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        session = server.create_speech_session_from_audio_bytes(
            text=tts_request.text,
            audio_bytes=audio_bytes,
            suffix=suffix,
            reading=tts_request.reading,
            fps=request.fps,
            base_t=request.base_t,
            idle_emotion_mode=request.idle_emotion_mode,
            emotion=resolve_request_emotion(request.emotion, server.last_brain_emotion),
            action=PROHIBITED_TERMS_ACTION if prohibited_term else None,
        )
        payload = session_payload(session)
        payload["tts_elapsed_ms"] = round(tts_elapsed_ms, 2)
        payload["tts_engine"] = server.tts_engine
        payload["tts_base_url"] = server.tts_base_url
        payload["character"] = request.character
        payload["emotion"] = request.emotion
        payload["tts_text"] = tts_text(tts_request.text)
        payload["speech_text"] = clean_text
        if tts_request.tts_params:
            payload["tts_params"] = tts_request.tts_params
        payload["prohibited"] = bool(prohibited_term)
        if prohibited_term:
            payload["prohibited_term"] = prohibited_term
            payload["user_text"] = request.text
        payload["face_react_audio_only_debug"] = FACE_REACT_AUDIO_ONLY_DEBUG
        return payload

    def _build_fixed_reply_session(
        server: "ChatbotPortraitServer",
        request: ChatCompleteSpeakRequest,
        reply_text: str,
        engine: str,
        model: str,
        viewer: dict | None = None,
        action: str | None = None,
    ) -> dict:
        """LLM を通さず、固定テキストを音声化してセッション payload を返す。

        /name 応答や機密解禁文など、決定論的に確定したテキストを
        キャラクターに喋らせるための共通ヘルパー。
        """
        clean_reply = speech_text(reply_text)
        if not clean_reply:
            raise HTTPException(status_code=502, detail="Fixed reply is empty after cleaning.")
        tts_request = ChatSpeakRequest(
            text=clean_reply,
            reading=clean_speech_markup(request.reading),
            character=request.character,
            emotion=request.emotion,
            text_language=request.text_language,
            fps=request.fps,
            base_t=request.base_t,
            idle_emotion_mode=request.idle_emotion_mode,
            speed=request.speed,
        )
        try:
            audio_bytes, suffix, tts_elapsed_ms = server.synthesize_tts(tts_request)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        session = server.create_speech_session_from_audio_bytes(
            text=clean_reply,
            audio_bytes=audio_bytes,
            suffix=suffix,
            reading=clean_speech_markup(request.reading),
            fps=request.fps,
            base_t=request.base_t,
            idle_emotion_mode=request.idle_emotion_mode,
            emotion=resolve_request_emotion(request.emotion, None),
            action=action,
        )
        payload = session_payload(session)
        payload["user_text"] = request.text
        payload["llm_reply"] = reply_text
        payload["llm_raw_reply"] = reply_text
        payload["tts_text"] = tts_text(clean_reply)
        payload["speech_text"] = clean_reply
        payload["face_react_audio_only_debug"] = FACE_REACT_AUDIO_ONLY_DEBUG
        payload["prohibited"] = False
        payload["llm_elapsed_ms"] = 0.0
        payload["llm_engine"] = engine
        payload["llm_base_url"] = ""
        payload["llm_model"] = model
        if viewer:
            payload["viewer"] = {
                "display_name": viewer.get("display_name"),
                "level": viewer.get("level"),
                "affinity": viewer.get("affinity"),
                "comment_count": viewer.get("comment_count"),
                "leveled_up": viewer.get("leveled_up", False),
            }
        payload["tts_elapsed_ms"] = round(tts_elapsed_ms, 2)
        payload["tts_engine"] = server.tts_engine
        payload["tts_base_url"] = server.tts_base_url
        payload["character"] = request.character
        payload["emotion"] = request.emotion
        return payload

    @app.post("/chat/complete_speak")
    def chat_complete_speak(request: ChatCompleteSpeakRequest):
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Text is empty.")
        llm_request = request
        # platform + user_id があれば視聴者を特定する。viewer_db が無ければスキップ。
        viewer: dict | None = None
        viewer_enabled = (
            viewer_db is not None
            and request.platform
            and request.user_id
        )
        if viewer_enabled:
            try:
                viewer = viewer_db.ensure_viewer(
                    request.platform, request.user_id,
                    default_name=request.author_name,
                )
            except Exception as exc:
                append_log(f"viewer_db ensure_viewer error={exc}")
                viewer = None
                viewer_enabled = False

        # ─── (1) /name コマンド: 呼び名登録して固定応答 (LLMを通さない) ───
        requested_name = parse_name_command(request.text)
        rejected_reply = name_rejected_reply(requested_name) if requested_name else None
        if rejected_reply:
            # 予約語・長すぎる呼び名は viewer_db に書かずに拒否する (なりすまし・誤登録防止)。
            append_log(
                f"/name 拒否: {requested_name!r} user_id={request.user_id!r}"
            )
            return _build_fixed_reply_session(
                server, request, rejected_reply,
                engine="Viewer Name Rejected", model="viewer_db:name_reserved",
                viewer=viewer,
            )
        if requested_name:
            if viewer_enabled:
                try:
                    viewer = viewer_db.set_display_name(request.platform, request.user_id, requested_name)
                except Exception as exc:
                    append_log(f"viewer_db set_display_name error={exc}")
            reply = name_registered_reply(requested_name)
            return _build_fixed_reply_session(
                server, request, reply, engine="Viewer Name Command", model="viewer_db:name",
                viewer=viewer,
            )

        # ─── 入力ガード: 未登録コマンド / インジェクション / 不自然文は無言で捨てる ───
        guard_reason = input_guard.check_input(request.text, request.input_origin)
        if guard_reason:
            append_log(
                f"input_guard reject mode={input_guard.MODE} reason={guard_reason} "
                f"origin={request.input_origin!r} user_id={request.user_id!r} text={request.text!r}"
            )
            if input_guard.MODE == "enforce":
                return Response(status_code=204)

        # NG ワードは機密キーワードより優先する (両方に登録された語でも、レベルに関係なく禁則事項)。
        prohibited_term = find_prohibited_term(request.text)

        # ─── (2) 機密キーワード判定: レベルに応じた固定文 (LLMを通さない) ───
        if viewer_db is not None and not prohibited_term:
            try:
                viewer_level = (viewer.get("level") if viewer else 1) or 1
                secret = viewer_db.check_secret(request.text, viewer_level)
            except Exception as exc:
                append_log(f"viewer_db check_secret error={exc}")
                secret = None
            if secret:
                return _build_fixed_reply_session(
                    server, request, secret["text"],
                    engine="Secret Unlock" if secret["unlocked"] else "Secret Locked",
                    model=f"viewer_db:secret:{secret['keyword']}",
                    viewer=viewer,
                )

        # ─── 既存の禁則事項辞書 (NGワード) も二重防御として残す ───
        if prohibited_term:
            reply = PROHIBITED_TERMS_REPLY
            model = "prohibited_terms_dictionary"
            llm_elapsed_ms = 0.0
        else:
            # ─── (3) 通常コメント: レベル加算 → brain で応答生成 ───
            leveled_up = False
            old_level = new_level = None
            if viewer_enabled:
                try:
                    viewer = viewer_db.add_comment_exp(
                        request.platform, request.user_id,
                        default_name=request.author_name,
                    )
                    leveled_up = viewer.get("leveled_up", False)
                    old_level = viewer.get("old_level")
                    new_level = viewer.get("new_level")
                except Exception as exc:
                    append_log(f"viewer_db add_comment_exp error={exc}")
            try:
                reply, model, llm_elapsed_ms = server.generate_brain_reply(llm_request, viewer=viewer)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            # レベルアップしたら応答末尾に一言を追加 (LLMを通さない)
            if leveled_up and new_level:
                name = viewer_display_name(viewer, request.author_name or "あなた")
                reply = reply + level_up_suffix(old_level, new_level, name, viewer=viewer)

        # 感情スタイル (character.yaml の voice.style_map) の決定に使う
        emotion_payload = None if prohibited_term else server.last_brain_emotion
        tts_request, clean_reply = build_tts_request_for_turn(llm_request, reply, emotion_payload)
        if not clean_reply:
            raise HTTPException(status_code=502, detail="Reply is empty after removing emoji.")
        try:
            audio_bytes, suffix, tts_elapsed_ms = server.synthesize_tts(tts_request)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        session = server.create_speech_session_from_audio_bytes(
            text=tts_request.text,
            audio_bytes=audio_bytes,
            suffix=suffix,
            reading=tts_request.reading,
            fps=request.fps,
            base_t=request.base_t,
            idle_emotion_mode=request.idle_emotion_mode,
            emotion=resolve_request_emotion(tts_request.emotion, server.last_brain_emotion),
            action=PROHIBITED_TERMS_ACTION if prohibited_term else None,
        )
        payload = session_payload(session)
        payload["user_text"] = request.text
        payload["llm_reply"] = reply
        payload["llm_raw_reply"] = reply
        payload["tts_text"] = tts_text(tts_request.text)
        payload["speech_text"] = clean_reply
        if tts_request.tts_params:
            payload["tts_params"] = tts_request.tts_params
        payload["face_react_audio_only_debug"] = FACE_REACT_AUDIO_ONLY_DEBUG
        payload["prohibited"] = bool(prohibited_term)
        if prohibited_term:
            payload["prohibited_term"] = prohibited_term
        payload["llm_elapsed_ms"] = round(llm_elapsed_ms, 2)
        if prohibited_term:
            payload["llm_engine"] = "Prohibited Terms"
        else:
            payload["llm_engine"] = "Brain"
        payload["llm_base_url"] = "" if prohibited_term else server.brain_base_url
        payload["llm_model"] = model
        # 感情・モード情報も返す (フロントの表情連動用)
        if not prohibited_term and server.last_brain_emotion:
            payload["brain_emotion"] = server.last_brain_emotion.get("emotion")
            payload["brain_mode"] = server.last_brain_emotion.get("mode")
            payload["brain_internal_state"] = server.last_brain_emotion.get("internal_state")
            # 表示用感情 (brain が返さない場合はキー自体を省く)
            if server.last_brain_emotion.get("display_emotion"):
                payload["brain_display_emotion"] = server.last_brain_emotion.get("display_emotion")
        # 視聴者情報を返す (オーバーレイ表示等に使える)
        if viewer:
            payload["viewer"] = {
                "display_name": viewer.get("display_name"),
                "level": viewer.get("level"),
                "affinity": viewer.get("affinity"),
                "comment_count": viewer.get("comment_count"),
                "leveled_up": viewer.get("leveled_up", False),
            }
        payload["tts_elapsed_ms"] = round(tts_elapsed_ms, 2)
        payload["tts_engine"] = server.tts_engine
        payload["tts_base_url"] = server.tts_base_url
        payload["character"] = request.character
        payload["emotion"] = request.emotion
        return payload

    def known_session(session_id: str) -> SpeechSession:
        session = server.sessions.get(session_id)
        if session is None:  # e.g. the frontend still holds an id from before a restart
            raise HTTPException(status_code=404, detail=f"Unknown speech session: {session_id}")
        return session

    @app.get("/speech/timeline/{session_id}")
    async def speech_timeline(session_id: str):
        return session_payload(known_session(session_id))

    @app.get("/speech/audio/{session_id}")
    async def speech_audio(session_id: str):
        audio_path = known_session(session_id).audio_path
        suffix = Path(audio_path).suffix.lower()
        media_type = "audio/wav"
        if suffix == ".mp3":
            media_type = "audio/mpeg"
        elif suffix == ".ogg":
            media_type = "audio/ogg"
        return FileResponse(audio_path, media_type=media_type)

    @app.get("/speech/frame/{session_id}.jpg")
    async def speech_frame_jpg(
        session_id: str,
        t: float = Query(0, ge=0),
        base_t: float | None = Query(None, ge=0),
        gaze_x: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_y: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_roll: float | None = Query(None, ge=-20.0, le=20.0),
        mask: int = Query(0, ge=0, le=1),
    ):
        known_session(session_id)
        started_at = time.perf_counter()
        jpg, render_ms, encode_ms = await server.render_session_frame(
            session_id,
            t,
            "JPEG",
            base_t=base_t,
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            gaze_roll=gaze_roll,
            pack_mask=bool(mask),
            defer=True,
        )
        route = "speech.frame.jpg+mask" if mask else "speech.frame.jpg"
        return image_response(route, jpg, "image/jpeg", "JPEG", render_ms, encode_ms, started_at)

    @app.get("/speech/frame/{session_id}.png")
    async def speech_frame_png(
        session_id: str,
        t: float = Query(0, ge=0),
        base_t: float | None = Query(None, ge=0),
        gaze_x: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_y: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_roll: float | None = Query(None, ge=-20.0, le=20.0),
        mask: int = Query(0, ge=0, le=1),
    ):
        # jpg 側と同じく mask を通す (可逆フレームでもサーバマスクを落とさない)。
        known_session(session_id)
        started_at = time.perf_counter()
        png, render_ms, encode_ms = await server.render_session_frame(
            session_id,
            t,
            "PNG",
            base_t=base_t,
            gaze_x=gaze_x,
            gaze_y=gaze_y,
            gaze_roll=gaze_roll,
            pack_mask=bool(mask),
            defer=True,
        )
        # idle.normal.png+rgba と同じ理由 (RGBA 直焼き込みへの分岐) で
        # route 名を +rgba にする。
        route = "speech.frame.png+rgba" if mask else "speech.frame.png"
        return image_response(route, png, "image/png", "PNG", render_ms, encode_ms, started_at)

    @app.get("/speech/pose/{session_id}.json")
    async def speech_pose(
        session_id: str,
        t: float = Query(0, ge=0),
        base_t: float | None = Query(None, ge=0),
        gaze_x: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_y: float = Query(0.0, ge=-1.0, le=1.0),
        gaze_roll: float | None = Query(None, ge=-20.0, le=20.0),
    ):
        # Head pose (degrees) for the matching speech frame so the WebGL frontend can rotate
        # the face normal map to track the head. Zeros if the session is unknown.
        if session_id not in server.sessions:
            return {"pitch": 0.0, "yaw": 0.0, "roll": 0.0, "blink": 0.0}
        return server.session_frame_pose(
            session_id, t, base_t=base_t, gaze_x=gaze_x, gaze_y=gaze_y, gaze_roll=gaze_roll
        )

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--character", required=True, help="Path to character.yaml.")
    parser.add_argument("--crop_factor", type=float, default=2.0)
    parser.add_argument("--gpu_index", type=int, default=None,
                        help="Physical CUDA device index to expose before loading models, e.g. 0 or 1.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--use_tensorrt_hybrid", action="store_true",
                        help="Use TensorRT engines for appearance, motion, spade, and stitching; keep warping in PyTorch. "
                             "Falls back to PyTorch if the engines are missing or do not load.")
    parser.add_argument("--tensorrt_engine_dir", default=None,
                        help="Directory containing TensorRT .engine files for hybrid mode.")
    args = parser.parse_args()
    try:
        character = load_face_character(Path(args.character))
    except FaceCharacterConfigError as exc:
        raise SystemExit(f"character.yaml error: {exc}")

    if args.gpu_index is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)

    # A lip image in the characters folder comes before the one loaded from the browser at every start.
    if default_lip_image().is_file():
        LIP_CURRENT_PATH.unlink(missing_ok=True)
    app = create_app(
        character,
        startup_face=startup_face_image(Path(args.character)),
        crop_factor=args.crop_factor,
        use_tensorrt_hybrid=args.use_tensorrt_hybrid,
        tensorrt_engine_dir=args.tensorrt_engine_dir,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
