"""Rule-based emotion state machine.

Keeps the character's emotional state, updates it from the emotion label an LLM
returns, and drives a 4-layer APT model (Affective Phase-Transition):
  1. Plutchik 8 emotions (derived from the discrete emotions)
  2. internal state A/E/S/C (Arousal / Energy / Stress / Control)
  3. mode (Normal / Flow / Excited / Rage / Fight / Freeze / Shutdown)
  4. ability modifiers c_cog / c_phy / c_ctrl
PAD (Pleasure-Arousal-Dominance) is tracked alongside.

State is held in memory only; nothing is persisted.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

logger = logging.getLogger("brain.emotion_engine")


# =============================================================
# Constants
# =============================================================
DISCRETE_EMOTIONS = [
    "joy",
    "sadness",
    "anger",
    "anger_serious",
    "surprise",
    "fear",
    "curiosity",
    "embarrassment",
]

# LLM が返す語彙外ラベル (calm/happy/curious等) → DISCRETE_EMOTIONS の正規化テーブル。
# json_schema の enum 強制が効かないストリーム経路で混入するため、update_from_llm() で使う。
EMOTION_LABEL_ALIASES: dict[str, str] = {
    "happy": "joy",
    "glad": "joy",
    "excited": "joy",
    "excitement": "joy",
    "cheerful": "joy",
    "curious": "curiosity",
    "interest": "curiosity",
    "interested": "curiosity",
    "calm": "neutral",
    "calmness": "neutral",
    "serene": "neutral",
    "serenity": "neutral",
    "relaxed": "neutral",
    "peaceful": "neutral",
    "sad": "sadness",
    "sorrow": "sadness",
    "angry": "anger",
    "mad": "anger",
    "surprised": "surprise",
    "amazed": "surprise",
    "scared": "fear",
    "afraid": "fear",
    "fearful": "fear",
    "anxious": "fear",
    "embarrassed": "embarrassment",
    "shy": "embarrassment",
    # 31B移行後に観測/想定される思索・情感系 (2026-08-05 pensive 実観測)
    "pensive": "curiosity",
    "thoughtful": "curiosity",
    "melancholic": "sadness",
    "melancholy": "sadness",
    "lonely": "sadness",
    "nostalgic": "sadness",
    "content": "neutral",
    "amused": "joy",
    "worried": "fear",
    # Plutchik 8基本のうちthe character vocabulary lacks (stream経路で素のPlutchik語が出ることがある。
    # PLUTCHIK_TO_DISCRETE と同じ対応)
    "anticipation": "curiosity",
    "disgust": "anger",
    "trust": "joy",
}


def _normalize_emotion_label(label: str | None) -> str | None:
    """感情ラベルの表記ゆれを吸収する (前後空白除去+小文字化+alias変換)。

    None/空文字はそのまま返す。DISCRETE_EMOTIONS/neutral に該当すればその値、
    EMOTION_LABEL_ALIASES にあれば正式ラベルに変換し、どちらでもなければ
    小文字化した文字列をそのまま返す (未知ラベル判定は呼び出し側に委ねる)。
    """
    if not label:
        return label
    normalized = label.strip().lower()
    if normalized in DISCRETE_EMOTIONS or normalized == "neutral":
        return normalized
    return EMOTION_LABEL_ALIASES.get(normalized, normalized)


# 各感情のPAD写像 (pleasure, arousal, dominance)
EMOTION_TO_PAD = {
    "neutral":        ( 0.0,  0.0,  0.0),
    "joy":            (+0.7, +0.5, +0.3),
    "sadness":        (-0.6, -0.4, -0.3),
    "anger":          (-0.3, +0.2, +0.0),
    "anger_serious":  (-0.5, +0.3, +0.5),
    "surprise":       (+0.1, +0.7,  0.0),
    "fear":           (-0.6, +0.5, -0.4),
    "curiosity":      (+0.4, +0.4, +0.1),
    "embarrassment":  (-0.1, +0.3, -0.3),
}


# =============================================================
# APT 統合用の新規定数
# =============================================================

# DISCRETE_EMOTIONS から Plutchik 8感情へのマッピング
DISCRETE_TO_PLUTCHIK = {
    "joy":            {"joy": 1.0},
    "sadness":        {"sadness": 1.0},
    "anger":          {"anger": 0.7},
    "anger_serious":  {"anger": 1.0, "disgust": 0.3},
    "surprise":       {"surprise": 1.0},
    "fear":           {"fear": 1.0},
    "curiosity":      {"anticipation": 0.8, "joy": 0.2},
    "embarrassment":  {"fear": 0.3, "surprise": 0.2},
    "neutral":        {},
}

PLUTCHIK_EMOTIONS = [
    "joy", "anger", "sadness", "fear",
    "surprise", "disgust", "trust", "anticipation",
]

APT_MODES = [
    "Normal", "Flow", "Excited", "Rage", "Fight", "Freeze", "Shutdown",
]

# 各モードでの能力修飾子 (c_cog, c_phy, c_ctrl) Normal=1.0 基準
MODE_MODIFIERS = {
    "Normal":   (1.0, 1.0, 1.0),
    "Flow":     (1.4, 1.2, 1.1),
    "Excited":  (0.6, 1.2, 0.5),
    "Rage":     (0.7, 1.3, 0.3),
    "Fight":    (1.5, 1.8, 0.7),
    "Freeze":   (0.2, 0.1, 0.4),
    "Shutdown": (0.5, 0.4, 0.6),
}

# モード別エネルギー収支率 (per minute、2026-08-12 に per second から変更)。
#
# 値そのものは apt_research/apt_simulator.py から移植したチューニング済みの比率で、
# 相対関係 (Fight が最も消耗、Normal が回復…) はそのまま維持している。
# 変えたのは時間単位だけ。
#
# 移植元は dt=0.1秒 で 80秒間を回すデモ用シミュレータで、その尺で energy が
# 目に見えて動くよう調整されていた。本番の dt は 5〜300秒 (DT_MIN/DT_MAX) で
# 配信は数時間続くため、per second のまま持ち込むと桁が合わない:
#   旧: Excited -0.025/秒 → 満タンから 40秒 で枯渇 / Normal +0.020/秒 → 50秒 で全回復
#   最小 dt の5秒でも1ステップで可動域の 10〜20% が動き、0 と 1.0 を往復していた
#   (2026-08-12 実測: 0 → 0.81 → 0 → 0.39 → 0 … と毎ターン振れる)。
#
# energy は「消耗して回復する予算」なので、平衡点を持たず 0/1 へ走り切ること自体は
# 正しい (同じ関数の stress は復元項 -0.05*S と飽和項 (1-S) を持つので settle する。
# arousal は指数追従。energy だけが純粋な線形累積で、これは意図どおり)。
# 直すべきは尺だけなので per minute に読み替える:
#   新: Excited 40分 で枯渇 / Rage 25分 / Fight 12.5分 / Normal 50分 で全回復
# 配信1本 (1〜3時間) の中で意味のある増減になり、かつ毎ターン振り切れない。
ENERGY_RATE = {
    "Normal":   +0.020,
    "Flow":     +0.005,
    "Excited":  -0.025,
    "Rage":     -0.040,
    "Fight":    -0.080,
    "Freeze":   +0.010,   # 凍結中も微かに回復 (動いてないので消耗しない)
    "Shutdown": +0.010,
}
# 上記を1秒あたりへ換算する係数。energy の式に使う dt はこれで割る。
_ENERGY_RATE_PERIOD_SEC = 60.0

# モード描写 (プロンプトに含める用)
MODE_DESCRIPTIONS = {
    "Normal":   "通常状態。バランスよく応答できる。",
    "Flow":     "集中して深い思考ができる状態。応答が深く、洞察的になりやすい。",
    "Excited":  "興奮状態。言葉が走り、思考の連鎖が浅くなる。テンション高め。",
    "Rage":     "怒りで燃えている状態。応答が短く激しく、制御が弱い。",
    "Fight":    "強い恐怖を力に変えている状態。普段以上の冴えと身体性を発揮。",
    "Freeze":   "頭が真っ白な状態。応答が短く、言葉が出にくい。",
    "Shutdown": "心が閉じている状態。応答が淡白で、感情の起伏が小さい。",
}

# モード遷移のデバウンス: 最低滞在秒数
MIN_DWELL_SECONDS = 8.0  # 会話イベントベースなので長め

# Shutdown の最大滞在秒数 (セーフティネット)。
# 配信者なので、心を閉じてもこの時間で必ず立ち直る。
# これが無いと「Shutdown指示→暗い発話→負感情→S高止まり→E枯渇」の
# 自己ループで永久に復帰できなくなる (実運用で発生した)。
SHUTDOWN_MAX_DWELL_SECONDS = 90.0
# Freeze も同様に固着する (実況の fear が累積加算で張り付き、
# 復帰条件 fear<0.35 が満たせない)。頭が真っ白は短時間の反応なので短めに。
FREEZE_MAX_DWELL_SECONDS = 60.0
# Rage / Fight も同様に固着する (2026-08-12 実測)。Rage は ENERGY_RATE -0.040/秒 で
# 自ら energy を枯渇させ、_transition_mode の Rage 分岐が
#   anger<0.3 かつ E<0.2 → Shutdown  /  anger<0.25 → Normal
# の順で判定するため、E が低いと Normal 側へ到達できない。
# 出口が Shutdown 一本になるので、そこが塞がれると永久に抜けられなくなる。
# anger 0.0 / stress 0.0 のまま5分間 Rage に留まる事例を観測した。
# 怒りは Shutdown より短時間で冷めるものとして、やや短めに設定する。
RAGE_MAX_DWELL_SECONDS = 60.0
FIGHT_MAX_DWELL_SECONDS = 60.0

# 経過時間 (dt) の上限・下限 (秒)
DT_MIN = 5.0
DT_MAX = 300.0  # 5分以上空いたら一旦 Normal 方向へ半減衰

@dataclass
class EmotionUpdate:
    """感情更新の結果"""
    primary: str
    intensity: float
    secondary: Optional[str]
    secondary_intensity: float
    pad: tuple[float, float, float]
    discrete: dict[str, float]
    delta: dict[str, float]
    event_summary: str
    # === APT 新規 ===
    mode: str = "Normal"
    mode_changed: bool = False
    modifiers_apt: dict[str, float] = field(default_factory=lambda: {"c_cog": 1.0, "c_phy": 1.0, "c_ctrl": 1.0})
    internal_state: dict[str, float] = field(default_factory=lambda: {"arousal": 0.3, "energy": 0.8, "stress": 0.1, "control": 1.0})



class EmotionEngine:
    """Rule-based emotion simulator (LLM emotion label -> APT dynamics)."""

    def __init__(self, baseline: Optional[dict] = None):
        # no per-emotion tendency table: defaults (decay 0.15, contagion 0.5) apply
        self.emotion_tendency: dict = {}
        self.baseline_mood = baseline if baseline is not None else {
            "valence": 0.0,
            "arousal": 0.0,
            "dominance": 0.0,
        }
        self.current_state = self._default_state()
        # startup safeguard: always begin in Normal with a fresh internal state
        self.current_state["mode"] = "Normal"
        self.current_state["mode_dwell_seconds"] = 0.0
        self.current_state["mode_entered_monotonic"] = time.monotonic()
        self.current_state["internal_state"] = {
            "arousal": 0.3, "energy": 0.8, "stress": 0.1, "control": 1.0,
        }
        self.current_state["modifiers_apt"] = {"c_cog": 1.0, "c_phy": 1.0, "c_ctrl": 1.0}
        self.current_state["discrete_emotions"] = {e: 0.0 for e in DISCRETE_EMOTIONS}
        self.current_state["plutchik"] = {e: 0.0 for e in PLUTCHIK_EMOTIONS}
        self.current_state["current_emotion"] = {
            "primary": "neutral", "intensity": 0.0,
            "secondary": None, "secondary_intensity": 0.0,
        }


    def _default_state(self) -> dict:
        """初期感情ステート (APT 拡張版)"""
        return {
            "schema_version": "2.0",  # APT統合で2.0へ
            "last_updated_iso": datetime.now().isoformat(),
            "current_emotion": {
                "primary": "neutral",
                "intensity": 0.0,
                "secondary": None,
                "secondary_intensity": 0.0,
            },
            "pad_vector": dict(zip(
                ["pleasure", "arousal", "dominance"],
                EMOTION_TO_PAD["neutral"],
            )),
            "discrete_emotions": {e: 0.0 for e in DISCRETE_EMOTIONS},
            "history": {"events": []},
            "modifiers": {
                "tired": 0.0,
                "energized": 0.0,
                "focused": 0.0,
                "distracted": 0.0,
            },
            # APT 拡張
            "plutchik": {e: 0.0 for e in PLUTCHIK_EMOTIONS},
            "internal_state": {
                "arousal": 0.3,
                "energy": 0.8,
                "stress": 0.1,
                "control": 1.0,
            },
            "mode": "Normal",
            "mode_dwell_seconds": 0.0,
            # モードに突入した時刻 (time.monotonic())。壁時計セーフティ
            # (maybe_force_recover) が経過時間を測るのに使う。
            # 永続化された値は起動時に必ず現在時刻で上書きされる (__init__ 参照)。
            "mode_entered_monotonic": time.monotonic(),
            "modifiers_apt": {
                "c_cog": 1.0,
                "c_phy": 1.0,
                "c_ctrl": 1.0,
            },
        }

    # ---------------------------------------------------------------
    # APT ヘルパー (apt_simulator.py から移植)
    # ---------------------------------------------------------------

    @staticmethod
    def _discrete_to_plutchik(discrete: dict) -> dict:
        """DISCRETE_EMOTIONS から Plutchik 8感情を計算"""
        plutchik = {e: 0.0 for e in PLUTCHIK_EMOTIONS}
        for emo_name, value in discrete.items():
            if emo_name.startswith("_") or not isinstance(value, (int, float)):
                continue
            mapping = DISCRETE_TO_PLUTCHIK.get(emo_name, {})
            for p_emo, weight in mapping.items():
                plutchik[p_emo] = min(1.0, plutchik[p_emo] + value * weight)
        return plutchik

    @staticmethod
    def _step_internal_state(state: dict, plutchik: dict, mode: str, dt: float) -> dict:
        """A/E/S/C の時間発展 (apt_simulator.py の step_state を移植)

        numpy 依存を使わず、Python組み込みの max/min でクリッピングする。

        注意: dt が大きい(最大 DT_MAX=300秒)場合、energy/stress の更新式は
        new_X = clip01(X + dt * dX) という素朴なオイラー積分のため、
        1ステップで ±1.0 を超えるジャンプが起きて 0/1 に張り付き、発散してしまう。
        arousal は alpha=dt/(dt+tau) の指数追従形式で既に対策済みだが、
        energy/stress/control は同じ対策が入っていないため、
        dt が大きい時のオイラー積分の発散対策として dt を5秒以下に分割積分する
        (arousal の指数追従と同趣旨)。
        """
        def clip01(x: float) -> float:
            return max(0.0, min(1.0, x))

        A, E, S, C = state["arousal"], state["energy"], state["stress"], state["control"]

        n = max(1, math.ceil(dt / 5.0))
        dt_sub = dt / n
        for _ in range(n):
            # Arousal: 強い感情で目標値が上がり、時定数で追従
            # 注意: dt*(-k*(A-target)) の形式は dt*k>1 で発散するため、
            # alpha = dt/(dt+tau) の指数追従形式にして必ず 0〜1 に収める。
            # tau が大きいほどゆっくり追従 (興奮が一気に上がらない)
            arousal_target = min(1.0, max(
                plutchik["fear"],
                plutchik["anger"],
                plutchik["joy"] * 0.9,
                plutchik["surprise"],
            ) + 0.3 * plutchik["anticipation"])
            tau_arousal = 25.0  # 時定数(秒)。dt=5秒なら alpha≈0.17 でテンポよく上がる
            alpha_a = dt_sub / (dt_sub + tau_arousal)
            new_A = A + alpha_a * (arousal_target - A)
            new_A = clip01(new_A)

            # Energy: モード固有の収支 + 高ストレス時の消耗
            # Shutdown/Freeze 中は「閉じて休んでいる」状態なのでストレス消耗を止める。
            # (止めないと S>0.525 で回復率を上回り、E が枯渇して永久に復帰できない)
            base_rate = ENERGY_RATE[mode]
            if mode in ("Shutdown", "Freeze"):
                stress_drain = 0.0
            else:
                stress_drain = 0.08 * max(0, S - 0.4)
            # ENERGY_RATE と stress_drain はどちらも「1分あたり」の量なので、
            # 同じ係数で秒へ換算する (片方だけ換算すると収支の釣り合いが崩れる)。
            dt_min = dt_sub / _ENERGY_RATE_PERIOD_SEC
            new_E = clip01(E + dt_min * (base_rate - stress_drain))

            # Stress: 負感情で蓄積、減衰は遅い
            stressor = (
                0.6 * plutchik["fear"]
                + 0.4 * plutchik["anger"]
                + 0.5 * plutchik["sadness"]
                + 0.2 * plutchik["disgust"]
            )
            if mode in ("Shutdown", "Freeze"):
                # 心を閉じている間は外部刺激が刺さりにくく、休息でストレスが抜けやすい
                stressor *= 0.3
                dS = 0.35 * stressor * (1 - S) - 0.12 * S
            else:
                dS = 0.35 * stressor * (1 - S) - 0.05 * S
            new_S = clip01(S + dt_sub * dS)

            # Control: 過剰覚醒と高ストレスで低下
            new_C = clip01(
                1.0 - 0.6 * max(0, new_A - 0.6) - 0.5 * new_S
            )

            A, E, S, C = new_A, new_E, new_S, new_C

        return {"arousal": A, "energy": E, "stress": S, "control": C}

    @staticmethod
    def _transition_mode(state: dict, plutchik: dict, mode: str) -> str:
        """モード遷移ロジック (apt_simulator.py の transition を移植)"""
        A, E, S = state["arousal"], state["energy"], state["stress"]
        em_fear = plutchik["fear"]
        em_anger = plutchik["anger"]
        em_joy = plutchik["joy"]
        em_sadness = plutchik["sadness"]
        em_anticipation = plutchik["anticipation"]
        
        if mode == "Normal":
            if em_fear > 0.85:
                return "Fight" if E > 0.4 else "Freeze"
            if em_anger > 0.80:
                return "Rage"
            # Excited は joy だけでなく Arousal も高い時のみ (連続の高揚で A が上がる)
            # A>0.75 にすることで、嬉しいコメントが3回ほど続いてから突入する
            if em_joy > 0.80 and A > 0.75:
                return "Excited"
            if em_sadness > 0.65 and S > 0.5:
                return "Shutdown"
            if S > 0.80:
                return "Shutdown"
            if 0.35 < A < 0.65 and em_anticipation > 0.4 and S < 0.4 and E > 0.4:
                return "Flow"
            return "Normal"
        
        if mode == "Fight":
            if E < 0.08:
                return "Freeze"
            if em_fear < 0.4:
                return "Normal"
            return "Fight"
        
        if mode == "Freeze":
            # 恐怖が収まったら復帰。または時間経過で E が回復したら復帰
            if em_fear < 0.35 and E > 0.15:
                return "Normal"
            # 強い joy でも復帰可能 (応援コメントで解凍)
            if em_joy > 0.5:
                return "Normal"
            return "Freeze"
        
        if mode == "Excited":
            if em_joy < 0.35 or E < 0.1:
                return "Normal"
            return "Excited"
        
        if mode == "Rage":
            if em_anger < 0.3 and E < 0.2:
                return "Shutdown"
            if em_anger < 0.25:
                return "Normal"
            return "Rage"
        
        if mode == "Shutdown":
            # 強い急性感情で蘇生
            if em_anger > 0.75 and E > 0.15:
                return "Rage"
            if em_fear > 0.7 and E > 0.3:
                return "Fight"
            if em_fear > 0.7:
                return "Freeze"
            # 応援コメント (joy) で復帰
            if em_joy > 0.5:
                return "Normal"
            # 自然回復: 悲しみが引き、E が回復したら
            # (旧条件 E>0.4 は E 枯渇時に永久に満たせなかったため緩和)
            if em_sadness < 0.35 and S < 0.6 and E > 0.25:
                return "Normal"
            return "Shutdown"
        
        if mode == "Flow":
            if max(em_fear, em_anger) > 0.4 or A > 0.8 or A < 0.3:
                return "Normal"
            return "Flow"
        
        return mode

    @staticmethod
    def _compute_modifiers(mode: str, internal_state: dict) -> dict:
        """能力修飾子: モード基本値 × エネルギー補正"""
        base = MODE_MODIFIERS[mode]
        E = internal_state["energy"]
        C = internal_state["control"]
        ef = 0.4 + 0.6 * E  # エネルギー補正係数
        return {
            "c_cog": base[0] * ef,
            "c_phy": base[1] * ef,
            "c_ctrl": base[2] * C,
        }

    def _compute_dt_seconds(self) -> float:
        """前回の更新からの経過秒数を計算 (上限・下限あり)"""
        try:
            last_iso = self.current_state.get("last_updated_iso")
            if not last_iso:
                return DT_MIN
            last = datetime.fromisoformat(last_iso)
            now = datetime.now()
            dt = (now - last).total_seconds()
            return max(DT_MIN, min(DT_MAX, dt))
        except Exception as e:
            logger.warning(f"dt計算失敗、{DT_MIN}秒として扱う: {e}")
            return DT_MIN

    def _step_apt(self, dt: float, force_normal_decay: bool = False,
                  allow_enter_negative_mode: bool = True) -> tuple[str, bool]:
        """APT 状態を1ステップ進める。

        allow_enter_negative_mode:
            False の場合、Shutdown/Freeze への「新規突入」を禁止する
            (既にそのモードにいる場合の維持・復帰は通常どおり)。
            自発発話 (独り言・実況) 用 — 自分の発話のネガティブさだけで
            心を閉じてしまう自己ループを構造的に断つ。突入契機は
            視聴者コメント等の外部イベントに限定する。

        Returns:
            (new_mode, mode_changed)
        """
        # 1. Plutchik 計算
        plutchik = self._discrete_to_plutchik(self.current_state["discrete_emotions"])
        self.current_state["plutchik"] = plutchik
        
        # 2. 内部状態の時間発展
        new_internal = self._step_internal_state(
            self.current_state["internal_state"],
            plutchik,
            self.current_state["mode"],
            dt,
        )
        self.current_state["internal_state"] = new_internal
        
        # 3. モード遷移判定
        old_mode = self.current_state["mode"]
        next_mode = self._transition_mode(new_internal, plutchik, old_mode)

        # 自発発話では Shutdown/Freeze への新規突入を禁止 (復帰方向は許可)
        if (not allow_enter_negative_mode
                and next_mode in ("Shutdown", "Freeze")
                and old_mode not in ("Shutdown", "Freeze")):
            logger.info(
                f"自発発話由来のため {old_mode} → {next_mode} への突入を抑止"
            )
            next_mode = old_mode

        # デバウンス: 非Normalモードへ入った直後はMIN_DWELL秒留まる
        # (緊急避難は例外)
        dwell = self.current_state.get("mode_dwell_seconds", 0.0)
        emergency = (plutchik["fear"] > 0.85) or (new_internal["energy"] < 0.05)
        if (next_mode != old_mode
                and old_mode != "Normal"
                and dwell < MIN_DWELL_SECONDS
                and not emergency):
            next_mode = old_mode  # 留まる

        # セーフティネット: Shutdown / Freeze に長く留まりすぎたら強制的に立ち直る。
        # The character is a streamer: even after closing off, it always comes back.
        # 復帰後すぐ再突入しないよう、内部状態と張り付いた負感情も減衰させる。
        _max_dwell = {
            "Shutdown": SHUTDOWN_MAX_DWELL_SECONDS,
            "Freeze": FREEZE_MAX_DWELL_SECONDS,
            "Rage": RAGE_MAX_DWELL_SECONDS,
            "Fight": FIGHT_MAX_DWELL_SECONDS,
        }
        if old_mode in _max_dwell and next_mode == old_mode and dwell >= _max_dwell[old_mode]:
            next_mode = "Normal"
            new_internal["stress"] = min(new_internal["stress"], 0.35)
            new_internal["energy"] = max(new_internal["energy"], 0.5)
            self.current_state["internal_state"] = new_internal
            # 負感情の張り付きを解く (fear が高いままだと Normal → 即 Freeze 再突入する)
            discrete = self.current_state.get("discrete_emotions", {})
            for emo in ("fear", "sadness", "anger", "anger_serious"):
                v = discrete.get(emo)
                if isinstance(v, (int, float)):
                    discrete[emo] = round(v * 0.3, 4)
            self.current_state["plutchik"] = self._discrete_to_plutchik(discrete)
            logger.info(
                f"{old_mode} 最大滞在時間 ({_max_dwell[old_mode]:.0f}s) 超過 → 強制復帰 "
                f"(S={new_internal['stress']:.2f} E={new_internal['energy']:.2f})"
            )
        
        mode_changed = (next_mode != old_mode)
        if mode_changed:
            self.current_state["mode"] = next_mode
            self.current_state["mode_dwell_seconds"] = 0.0
            self.current_state["mode_entered_monotonic"] = time.monotonic()
        else:
            self.current_state["mode_dwell_seconds"] = dwell + dt
        
        # 4. 修飾子更新
        self.current_state["modifiers_apt"] = self._compute_modifiers(
            self.current_state["mode"], new_internal
        )
        
        return self.current_state["mode"], mode_changed

    def maybe_force_recover(self) -> bool:
        """Wall-clock (time.monotonic) safety net for stuck negative modes.

        _step_apt only runs when an update arrives; with no input the engine
        would never get a chance to leave Shutdown/Freeze/Rage/Fight. This lets
        a poller check by wall-clock time alone.

        Returns True if a forced recovery to Normal was performed.
        """
        mode = self.current_state.get("mode")
        max_dwell = {
            "Shutdown": SHUTDOWN_MAX_DWELL_SECONDS,
            "Freeze": FREEZE_MAX_DWELL_SECONDS,
            "Rage": RAGE_MAX_DWELL_SECONDS,
            "Fight": FIGHT_MAX_DWELL_SECONDS,
        }.get(mode)
        if max_dwell is None:
            return False

        entered = self.current_state.get("mode_entered_monotonic")
        if entered is None:
            self.current_state["mode_entered_monotonic"] = time.monotonic()
            return False

        if time.monotonic() - entered < max_dwell:
            return False

        internal_state = self.current_state.get("internal_state", {})
        internal_state["stress"] = min(internal_state.get("stress", 0.0), 0.35)
        internal_state["energy"] = max(internal_state.get("energy", 0.0), 0.5)
        self.current_state["internal_state"] = internal_state

        discrete = self.current_state.get("discrete_emotions", {})
        for emo in ("fear", "sadness", "anger", "anger_serious"):
            v = discrete.get(emo)
            if isinstance(v, (int, float)):
                discrete[emo] = round(v * 0.3, 4)
        self.current_state["discrete_emotions"] = discrete
        self.current_state["plutchik"] = self._discrete_to_plutchik(discrete)

        self.current_state["mode"] = "Normal"
        self.current_state["mode_dwell_seconds"] = 0.0
        self.current_state["mode_entered_monotonic"] = time.monotonic()
        self.current_state["modifiers_apt"] = self._compute_modifiers("Normal", internal_state)

        logger.info(
            f"{mode} max dwell ({max_dwell:.0f}s) exceeded -> forced recovery "
            f"S={internal_state['stress']:.2f} E={internal_state['energy']:.2f}"
        )
        return True


    # ---------------------------------------------------------------
    # 主要API (既存インターフェース)
    # ---------------------------------------------------------------

    def apply_decay(self, elapsed_seconds: float = 30.0) -> None:
        """時間経過による減衰 (discrete_emotions のみ)"""
        steps = max(0.1, elapsed_seconds / 30.0)
        discrete = self.current_state["discrete_emotions"]
        for emo, value in list(discrete.items()):
            if emo.startswith("_") or not isinstance(value, (int, float)):
                continue
            tendency = self.emotion_tendency.get(emo, {})
            decay_rate = tendency.get("decay_rate", 0.15)
            new_value = value * ((1.0 - decay_rate) ** steps)
            new_value = max(0.0, new_value)
            discrete[emo] = round(new_value, 4)

    def update_from_llm(
        self,
        emotion_label: str,
        intensity: float,
        secondary_label: Optional[str] = None,
        secondary_intensity: float = 0.0,
        input_polarity: Optional[str] = None,
        event_summary: str = "",
        allow_enter_negative_mode: bool = True,
    ) -> EmotionUpdate:
        """LLMから抽出された感情ラベルで状態を更新する。

        既存処理(PAD/discrete更新)に加えて、APT層も自動的に更新される。
        """
        emotion_label = _normalize_emotion_label(emotion_label)
        if emotion_label not in DISCRETE_EMOTIONS and emotion_label != "neutral":
            logger.warning(f"未知の感情ラベル: {emotion_label}, neutralとして扱う")
            emotion_label = "neutral"

        intensity = max(0.0, min(1.0, intensity))
        secondary_intensity = max(0.0, min(1.0, secondary_intensity))

        # 1. dt を最初に計算 (last_updated_iso 更新前)
        dt = self._compute_dt_seconds()

        # 2. 既存処理: 減衰 (実経過秒数 dt に比例させる)
        self.apply_decay(elapsed_seconds=dt)

        # 3. aggressive入力 + anger_serious の場合、他感情を抑制
        if input_polarity == "aggressive" and emotion_label == "anger_serious":
            discrete = self.current_state["discrete_emotions"]
            for emo, value in list(discrete.items()):
                if emo.startswith("_") or not isinstance(value, (int, float)):
                    continue
                if emo != "anger_serious":
                    discrete[emo] = round(value * 0.3, 4)

        # 4. 既存処理: 主感情・副感情の加算
        discrete = self.current_state["discrete_emotions"]
        delta: dict[str, float] = {}

        if emotion_label != "neutral":
            tendency = self.emotion_tendency.get(emotion_label, {})
            contagion = tendency.get("contagion", 0.5)
            additive = intensity * (0.5 + 0.5 * contagion)
            old_val = discrete.get(emotion_label, 0.0)
            new_val = min(1.0, old_val + additive * (1.0 - old_val * 0.5))
            delta[emotion_label] = round(new_val - old_val, 4)
            discrete[emotion_label] = round(new_val, 4)

        secondary_label = _normalize_emotion_label(secondary_label)
        if secondary_label and secondary_label in DISCRETE_EMOTIONS:
            tendency = self.emotion_tendency.get(secondary_label, {})
            contagion = tendency.get("contagion", 0.5)
            additive = secondary_intensity * (0.5 + 0.5 * contagion) * 0.7
            old_val = discrete.get(secondary_label, 0.0)
            new_val = min(1.0, old_val + additive * (1.0 - old_val * 0.5))
            delta[secondary_label] = round(new_val - old_val, 4)
            discrete[secondary_label] = round(new_val, 4)

        # 5. 既存処理: 主感情の再決定
        valid_discrete = {
            k: v for k, v in discrete.items()
            if not k.startswith("_") and isinstance(v, (int, float))
        }
        sorted_emos = sorted(
            valid_discrete.items(), key=lambda x: x[1], reverse=True
        )
        new_primary, new_primary_int = sorted_emos[0] if sorted_emos else ("neutral", 0.0)
        new_secondary, new_secondary_int = (
            sorted_emos[1] if len(sorted_emos) > 1 and sorted_emos[1][1] > 0.15 else (None, 0.0)
        )
        if new_primary_int < 0.1:
            new_primary = "neutral"
            new_primary_int = 0.0
            new_secondary = None

        # 6. 既存処理: PAD更新
        pad = self._compute_pad(new_primary, new_primary_int, new_secondary, new_secondary_int)

        # 7. 既存処理: ステート保存
        self.current_state["current_emotion"] = {
            "primary": new_primary,
            "intensity": round(new_primary_int, 4),
            "secondary": new_secondary,
            "secondary_intensity": round(new_secondary_int, 4),
        }
        self.current_state["pad_vector"] = {
            "pleasure": round(pad[0], 4),
            "arousal": round(pad[1], 4),
            "dominance": round(pad[2], 4),
        }

        # 8. ★ APT 層の更新
        old_mode = self.current_state["mode"]
        new_mode, mode_changed = self._step_apt(
            dt, allow_enter_negative_mode=allow_enter_negative_mode
        )
        if mode_changed:
            logger.info(f"APTモード遷移: {old_mode} → {new_mode} (dt={dt:.1f}秒)")

        # 9. 最終: last_updated_iso 更新
        self.current_state["last_updated_iso"] = datetime.now().isoformat()

        # 10. 履歴に追加
        event = {
            "ts": datetime.now().isoformat(),
            "input_polarity": input_polarity,
            "emotion_label": emotion_label,
            "intensity": intensity,
            "delta": delta,
            "summary": event_summary[:80],
            "mode": new_mode,
            "mode_changed": mode_changed,
        }
        history = self.current_state.setdefault("history", {"events": []})
        history["events"].append(event)
        history["events"] = history["events"][-10:]

        return EmotionUpdate(
            primary=new_primary,
            intensity=new_primary_int,
            secondary=new_secondary,
            secondary_intensity=new_secondary_int,
            pad=pad,
            discrete=dict(discrete),
            delta=delta,
            event_summary=event_summary,
            mode=new_mode,
            mode_changed=mode_changed,
            modifiers_apt=dict(self.current_state["modifiers_apt"]),
            internal_state=dict(self.current_state["internal_state"]),
        )

    def _compute_pad(
        self,
        primary: str,
        primary_int: float,
        secondary: Optional[str],
        secondary_int: float,
    ) -> tuple[float, float, float]:
        """主感情と副感情からPADベクトルを計算"""
        baseline = (
            self.baseline_mood.get("valence", 0.0),
            self.baseline_mood.get("arousal", 0.0),
            self.baseline_mood.get("dominance", 0.0),
        )
        if primary == "neutral":
            return baseline
        p1 = EMOTION_TO_PAD.get(primary, (0.0, 0.0, 0.0))
        if secondary and secondary in EMOTION_TO_PAD:
            p2 = EMOTION_TO_PAD[secondary]
            w1 = primary_int
            w2 = secondary_int * 0.7
            total = w1 + w2 + 0.001
            mixed = tuple(
                (p1[i] * w1 + p2[i] * w2) / total for i in range(3)
            )
        else:
            mixed = tuple(p1[i] * primary_int for i in range(3))
        blend = max(primary_int, secondary_int)
        return tuple(
            mixed[i] * blend + baseline[i] * (1.0 - blend) for i in range(3)
        )

    def get_state_for_prompt(self) -> dict:
        """prompt_builder の Layer 2 で使うフォーマット済み情報"""
        ce = self.current_state["current_emotion"]
        mode = self.current_state["mode"]
        internal = self.current_state["internal_state"]
        modifiers = self.current_state["modifiers_apt"]
        
        # 数値を語彙化
        def categorize(v: float) -> str:
            if v >= 0.7: return "高"
            if v >= 0.4: return "中"
            return "低"
        
        return {
            "primary_emotion": ce["primary"],
            "intensity": ce["intensity"],
            "mode": mode,
            "mode_description": MODE_DESCRIPTIONS[mode],
            "energy_level": categorize(internal["energy"]),
            "stress_level": categorize(internal["stress"]),
            "arousal_level": categorize(internal["arousal"]),
            "c_cog": modifiers["c_cog"],
            "c_phy": modifiers["c_phy"],
            "c_ctrl": modifiers["c_ctrl"],
        }

    def get_summary(self) -> str:
        """現在の感情を一言で要約 (デバッグ用)"""
        ce = self.current_state["current_emotion"]
        mode = self.current_state["mode"]
        return f"{ce['primary']}({ce['intensity']:.2f}) [mode={mode}]"


def summarize(engine: EmotionEngine) -> dict:
    """Snapshot of the current emotion for the /api/emotion endpoint."""
    st = engine.current_state
    ce = st["current_emotion"]
    clean = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    return {
        "primary": ce["primary"], "intensity": ce["intensity"],
        "secondary": ce["secondary"], "secondary_intensity": ce.get("secondary_intensity", 0.0),
        "pad": clean(st["pad_vector"]), "discrete": clean(st.get("discrete_emotions", {})),
        "mode": st.get("mode", "Normal"),
        "internal_state": clean(st.get("internal_state", {})),
        "modifiers_apt": clean(st.get("modifiers_apt", {})),
        "plutchik": clean(st.get("plutchik", {})),
    }
