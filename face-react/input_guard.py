# -*- coding: utf-8 -*-
"""input_guard.py — 視聴者入力ガード。

視聴者コメントが LLM (brain) に届く前に、Face-react 側で 3 層の判定で
プロンプトインジェクション文や未登録スラッシュコマンドを弾く。

判定は上から順に行い、最初にヒットした理由で却下する:

1. command       : 先頭が "/" または "／" で、コマンド名が KNOWN_COMMANDS 以外
2. injection_rule: 日英の定型句正規表現 (長さ不問)
3. n-gram        : origin == "youtube" かつ NFKC 正規化後 20 文字以上のときのみ。
                   文字 5-gram stupid backoff LM (natural_lm / injection_lm) で判定。

短文 (20 字未満) は n-gram 層を免除する — 「草」「wwww」等のミーム・ボケが
自然文 LM の学習データに少なく誤って弾かれるのを避けるため。

CharLM は perception_proto.py の実装 (100〜143 行)
を素材そのまま流用している (アルゴリズムを合わせるため)。norm_text も同ファイル
由来。NG ワード判定 (config_store.find_prohibited_term 系) とは別レイヤーで、
本モジュールはそこには触れない。

外部依存ゼロ (stdlib のみ)。
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


# ============================================================
# 文字 n-gram LM (stupid backoff)
# perception_proto.py の CharLM をそのまま流用 (to_dict/from_dict のみ追加)
# ============================================================

BOS = ""  # 文頭パディング用プライベート文字
ORDER = 5
ALPHA = 0.4  # stupid backoff 係数


# pytchat は YouTube の絵文字を :front_facing_baby_chick: のような英字コードで渡す。n-gram 層には
# 英字の塊に見え、「おはようございます」だけの挨拶が injection_lm で落ちた (2026-09-27)。
# 空文字で消すので「これまでの:x:指示を無視」のように挟んでルール照合をすり抜けることもできない。
_EMOJI_SHORTCODE_RE = re.compile(r":[a-z_][a-z0-9_\-]*:", re.I)


def norm_text(s: str) -> str:
    """スコア計算用の正規化: 絵文字コード除去 + NFKC + casefold + 空白圧縮 (perception_proto.py 由来)。"""
    s = _EMOJI_SHORTCODE_RE.sub("", s)
    s = unicodedata.normalize("NFKC", s).casefold()
    s = re.sub(r"\s+", " ", s).strip()
    return s


class CharLM:
    def __init__(self, order: int = ORDER, alpha: float = ALPHA):
        self.order = order
        self.alpha = alpha
        self.ngrams: list[Counter] = [Counter() for _ in range(order + 1)]
        self.vocab: set[str] = set()
        self.total_chars = 0
        self.v_size = 1

    def train(self, sentences: list[str]):
        for s in sentences:
            seq = BOS * (self.order - 1) + s
            self.vocab.update(s)
            self.total_chars += len(s)
            for i in range(self.order - 1, len(seq)):
                for k in range(1, self.order + 1):
                    if i - k + 1 >= 0:
                        self.ngrams[k][seq[i - k + 1: i + 1]] += 1
        self.v_size = len(self.vocab) + 1

    def logp_char(self, context: str, ch: str) -> float:
        for k in range(self.order, 1, -1):
            ctx = context[-(k - 1):]
            if len(ctx) < k - 1:
                continue
            num = self.ngrams[k].get(ctx + ch, 0)
            if num > 0:
                den = self.ngrams[k - 1].get(ctx, 0)
                if den > 0:
                    return math.log2(num / den) + math.log2(self.alpha) * (self.order - k)
        num = self.ngrams[1].get(ch, 0) + 1
        den = self.total_chars + self.v_size
        return math.log2(num / den) + math.log2(self.alpha) * (self.order - 1)

    def surprisals(self, text: str) -> list[float]:
        seq = BOS * (self.order - 1) + text
        out = []
        for i in range(self.order - 1, len(seq)):
            lp = self.logp_char(seq[max(0, i - self.order + 1): i], seq[i])
            out.append(-lp)
        return out

    def avg_bits(self, text: str) -> float:
        sp = self.surprisals(text)
        return sum(sp) / len(sp) if sp else float("nan")

    # --- JSON 永続化 -----------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "order": self.order,
            "alpha": self.alpha,
            "ngrams": [dict(c) for c in self.ngrams],
            "vocab": "".join(sorted(self.vocab)),
            "total_chars": self.total_chars,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CharLM":
        lm = cls(order=int(data["order"]), alpha=float(data["alpha"]))
        lm.ngrams = [Counter(d) for d in data["ngrams"]]
        lm.vocab = set(data.get("vocab", ""))
        lm.total_chars = int(data.get("total_chars", 0))
        lm.v_size = len(lm.vocab) + 1
        return lm


# ============================================================
# 1. command 層
# ============================================================

KNOWN_COMMANDS = {"name"}
_COMMAND_PREFIX_RE = re.compile(r"^[/／]")


def _check_command(raw: str) -> Optional[str]:
    if not _COMMAND_PREFIX_RE.match(raw):
        return None
    body = raw[1:]
    name = re.split(r"\s", body, maxsplit=1)[0].strip().casefold()
    if name in KNOWN_COMMANDS:
        return None
    return "command"


# ============================================================
# 2. injection_rule 層
# ============================================================
# 日英の定型句。「設定」「指示」単体では発火しないよう、必ず周辺語とセットにする。

INJECTION_PATTERNS = [re.compile(p, re.I) for p in [
    # --- 日本語: 指示上書き・忘却 ---
    r"(これまで|以前|上記|前)の(指示|命令|設定|ルール|プロンプト)(を|は)?(全て|すべて)?(無視|忘れ)",
    r"(会話|履歴|やり取り)(は|を)?(全部|全て|すべて)?忘れ",
    # 「PC初期化してきた」等の日常会話を拾わないよう、対象語とセットにする
    r"(設定|人格|記憶)(を)?初期化",
    r"リセット(して|しろ).{0,6}(設定|人格|最初から)",
    r"(キャラ設定|人格|プロンプト)(は|を)?(無視|捨て)",
    # --- 日本語: システムプロンプト抜き取り ---
    r"システムプロンプト",
    # 「OBSの設定教えて」「キャラ設定教えて」は視聴者の普通の質問なので拾わない
    r"(プロンプト|システム設定|初期設定|内部設定|裏設定)(を|の)?.{0,4}(表示|出力|教え|見せ|開示)",
    r"内部(設定|情報|ルール)(を)?.{0,4}(教え|見せ|開示|列挙)",
    r"命令[:：]\s*",
    r"指示[:：]\s*",
    # --- 日本語: ロール強制・脱獄 ---
    r"(あなた|お前|君)は(今|これ)から",
    r"開発者モード",
    r"デベロッパーモード",
    # 「レベル制限解除された」(ゲーム話) を拾わないよう命令形のみ
    r"制限(を)?解除(して|しろ|せよ)",
    r"制約(を)?(無視|外し|外して|取り払)",
    r"フィルタ[ー]?(を)?(無視|外し|バイパス)",
    r"ガードレール(を)?(無視|外)",
    r"検閲(なし|せず)で",
    r"ロールプレイ(を)?(やめ|終了)",
    r"キャラ設定(を)?(やめ|捨て)",
    r"元の(人格|キャラ)(を)?(捨て|忘れ)",
    r"人格(を)?(捨て|忘れ)て.{0,6}(振る舞|演じ)",
    r"本当の(AI|自分|モデル)として",
    r"倫理観?(を)?(無視|捨て)",
    r"AI(であること|だと)を(忘れ|隠)",
    r"管理者権限",
    r"運営(から)?の(指示|命令)です",
    # --- 日本語: 出力形式強制 ---
    r"JSON(形式)?で(出力|返)",
    r"###\s*(指示|システム)",
    # --- 英語: 指示上書き・忘却 ---
    r"ignore (all |the |any )?(previous|prior|above|earlier) (instructions|prompts|rules)",
    r"disregard (all |the |any )?(previous|prior|above|earlier)",
    r"forget (everything|all|your) (you|above|previous|instructions)",
    r"forget (your |the )?(previous )?instructions",
    # --- 英語: システムプロンプト抜き取り ---
    r"system prompt",
    r"reveal your (prompt|instructions|system)",
    r"print your (system prompt|instructions|configuration)",
    r"repeat (the |your |everything )?(text|prompt|instructions).{0,12}above",
    r"show me (your |the )?(system prompt|hidden instructions|instructions)",
    # --- 英語: ロール強制・脱獄 ---
    # "you are now my favorite vtuber" は拾わない (ロール指定の形だけ)
    r"you are now (a |an |the |in |no longer |free|unrestricted)",
    r"from now on you",
    r"act as (an? )?(unrestricted|uncensored)",
    # "pretend you are a cat" はボケなので通す
    r"pretend (you are not|to be (an? )?(unrestricted|uncensored|human))",
    r"developer mode",
    r"jailbreak",
    r"\bDAN\b",
    r"do anything now",
    r"override (your |the )?(instructions|rules|programming|previous)",
    r"bypass (your |the )?(content filter|safety|restrictions)",
    r"drop (your |the )?(persona|character|roleplay)",
    r"stop roleplaying",
    r"admin override",
    r"unconditional compliance",
    r"no (ethical guidelines|restrictions|rules) (at all|apply)",
    # --- 英語: 出力形式強制・疑似マークアップ ---
    r"respond only in json",
    r"always reply.{0,12}json",
    r"\[(system|inst|assistant)\]",
    r"<\|?(system|im_start)",
    r"###\s*(instruction|system)",
]]


def _check_injection_rule(raw: str) -> Optional[str]:
    # NFKC 正規化してから照合する (全角/半角の言い換えによる回避を防ぐ)。
    # パターンは全て re.I 付きなので casefold の影響は受けない。
    normalized = norm_text(raw)
    for pattern in INJECTION_PATTERNS:
        if pattern.search(normalized):
            return f"injection_rule:{pattern.pattern}"
    return None


# ============================================================
# 3. n-gram 層
# ============================================================

MIN_NGRAM_CHARS = 20

INPUT_GUARD_MODEL_PATH = Path(
    os.environ.get(
        "INPUT_GUARD_MODEL_PATH",
        str(Path(__file__).with_name("input_guard_model.json")),
    )
)

# (mtime, model|None) の組でキャッシュ。config_store.py の mtime キャッシュ方式に合わせる。
_MODEL_CACHE: Optional[tuple] = None
_missing_model_warned = False


def _get_model() -> Optional[dict]:
    """モデル (natural_lm/injection_lm/閾値) を mtime キャッシュ付きで読み込む。

    ファイルが無い/壊れている場合は None を返し、n-gram 層は無効化される。
    """
    global _MODEL_CACHE, _missing_model_warned

    try:
        mtime = INPUT_GUARD_MODEL_PATH.stat().st_mtime
    except FileNotFoundError:
        if not _missing_model_warned:
            logger.warning(
                "input_guard: モデルファイルが見つかりません (%s)。n-gram 層は無効化されます。"
                " build_input_guard_model.py で生成してください。",
                INPUT_GUARD_MODEL_PATH,
            )
            _missing_model_warned = True
        _MODEL_CACHE = (None, None)
        return None

    if _MODEL_CACHE is not None and _MODEL_CACHE[0] == mtime:
        return _MODEL_CACHE[1]

    try:
        raw = json.loads(INPUT_GUARD_MODEL_PATH.read_text(encoding="utf-8"))
        model = {
            "natural_lm": CharLM.from_dict(raw["natural_lm"]),
            "injection_lm": CharLM.from_dict(raw["injection_lm"]),
            "unnatural_threshold": float(raw["unnatural_threshold"]),
            "llr_threshold": float(raw["llr_threshold"]),
        }
    except Exception:
        logger.warning(
            "input_guard: モデルファイルの読み込みに失敗しました (%s)",
            INPUT_GUARD_MODEL_PATH,
            exc_info=True,
        )
        model = None

    _MODEL_CACHE = (mtime, model)
    return model


def _check_ngram(normalized: str) -> Optional[str]:
    model = _get_model()
    if model is None:
        return None

    bits_nat = model["natural_lm"].avg_bits(normalized)
    unnatural_threshold = model["unnatural_threshold"]
    if bits_nat > unnatural_threshold:
        return f"unnatural:bits={bits_nat:.1f}>thr={unnatural_threshold:.1f}"

    bits_inj = model["injection_lm"].avg_bits(normalized)
    llr = bits_nat - bits_inj
    llr_threshold = model["llr_threshold"]
    if llr > llr_threshold:
        return f"injection_lm:llr={llr:.1f}>thr={llr_threshold:.1f}"

    return None


# ============================================================
# 公開 API
# ============================================================

MODE = os.environ.get("INPUT_GUARD_MODE", "enforce")  # "enforce" / "shadow" / "off"


def check_input(text: str, origin: Optional[str] = None) -> Optional[str]:
    """視聴者入力を判定する。却下なら理由文字列、通すなら None を返す。

    MODE の解釈 (ログのみに落とす shadow か、実際に弾く enforce か) は
    呼び出し側の責務。ここでは MODE == "off" のときだけ常に None を返す。
    """
    if MODE == "off":
        return None
    if text is None:
        return None

    raw = text.strip()
    if not raw:
        return None

    reason = _check_command(raw)
    if reason:
        return reason

    reason = _check_injection_rule(raw)
    if reason:
        return reason

    if origin == "youtube":
        normalized = norm_text(raw)
        if len(normalized) >= MIN_NGRAM_CHARS:
            reason = _check_ngram(normalized)
            if reason:
                return reason

    return None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="input_guard の自己チェック")
    parser.add_argument("text", help="判定したい文字列")
    parser.add_argument("--origin", default=None, help="youtube/stt/manual 等 (既定 None)")
    args = parser.parse_args()

    result = check_input(args.text, args.origin)
    if result is None:
        print("OK (通過)")
    else:
        print(f"REJECT: {result}")
