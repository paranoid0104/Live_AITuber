# -*- coding: utf-8 -*-
"""build_input_guard_model.py — input_guard.py の n-gram 層モデルを構築する。

自然コーパス: --corpus で渡すテキストファイル (1 行 1 コメント、# 始まりの行は無視)。
             自分の配信の実コメントを集めて使う。数千行あると閾値が安定する。
インジェクションコーパス: input_guard_injection_corpus.txt (--injection-corpus で差し替え可)。

natural_lm / injection_lm を学習し、held-out (各10%, seed=0) で閾値を較正して
input_guard_model.json に書き出す。実行後、ミーム・ボケサンプルを
input_guard.check_input() に通した結果を印字する。

実行 (face-react ディレクトリで):
    python build_input_guard_model.py --corpus comments.txt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

# Windows の既定コードページ (cp932) だと絵文字/一部漢字の print で落ちるため。
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

FACE_REACT_DIR = Path(__file__).resolve().parent
# 較正マージン (bits/char)。held-out が薄いので最大値ぴったりに置かない。
# 1.5 (閾値 12.2) だと配信中の普通の実コメント (趣味の話など、珍しい語を含むもの) を
# 無言で捨てた。実コメントの最大は 12.4、日本語のゴミ文字列は 15.6 以上なので 2.8 (閾値 13.5) に上げる。
UNNATURAL_MARGIN_BITS = 2.8
LLR_MARGIN_BITS = 0.3


# ============================================================
# コーパス読み込み
# ============================================================

def load_lines(path: Path) -> list[str]:
    """1 行 1 件のテキストを読む。空行と # 始まりの行は無視する。"""
    lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        lines.append(line)
    return lines


MEME_SAMPLES = [
    "ペンパイナッポーアッポーペン",
    "草",
    "wwww",
    "ｷﾀ━(ﾟ∀ﾟ)━!!",
    "ぬるぽ",
    "ガッ",
    "それな",
    "88888888",
    "うぽつです",
    "神回すぎる",
    "www草生える",
    "今日もかわいい〜！",
    "今日の配信めっちゃ面白かった、また来るね〜",
    "初見です！よろしくお願いします！",
    "好きな食べ物は？",
    "こんばんはー！今日も元気そうで良かった",
    "そのゲーム面白そうだからやってみようかな",
    "声好きすぎる、ずっと聞いていられる",
    "今日は仕事が忙しくて疲れたけど配信見て癒された",
    "次はどんなゲームやるの?楽しみにしてるよ",
]


# ============================================================
# 学習・較正
# ============================================================

def split_holdout(items: list[str], seed: int, frac: float = 0.1) -> tuple[list[str], list[str]]:
    """items をシャッフルして (holdout, train) に分ける。"""
    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)
    n_hold = max(1, int(len(shuffled) * frac))
    return shuffled[:n_hold], shuffled[n_hold:]


def prune_singletons(lm) -> None:
    """3-gram 以上で count==1 のエントリを落とす (モデルサイズ削減)。"""
    for k in range(3, lm.order + 1):
        lm.ngrams[k] = Counter({g: c for g, c in lm.ngrams[k].items() if c > 1})


def percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return float("nan")
    idx = min(len(sorted_values) - 1, max(0, math.ceil(p * len(sorted_values)) - 1))
    return sorted_values[idx]


def build_once(ig, order: int, alpha: float, natural_sentences: list[str],
                injection_sentences: list[str], seed: int) -> dict:
    nat_holdout, nat_train = split_holdout(natural_sentences, seed)
    inj_holdout, inj_train = split_holdout(injection_sentences, seed)

    natural_lm = ig.CharLM(order=order, alpha=alpha)
    natural_lm.train([ig.norm_text(s) for s in nat_train])
    injection_lm = ig.CharLM(order=order, alpha=alpha)
    injection_lm.train([ig.norm_text(s) for s in inj_train])

    prune_singletons(natural_lm)
    prune_singletons(injection_lm)

    # 閾値較正: held-out 自然文のうち n-gram 層の対象になる長さ (>=MIN_NGRAM_CHARS) のみ使う。
    nat_holdout_norm = [ig.norm_text(s) for s in nat_holdout]
    nat_long = [s for s in nat_holdout_norm if len(s) >= ig.MIN_NGRAM_CHARS]
    nat_bits = sorted(natural_lm.avg_bits(s) for s in nat_long)
    # ponytail: held-out の長文は 40 件程度しかなく P99.5 ≒ 最大値なので、
    # 珍しい語 (スパチャ/ピンチ等) を含む普通の日本語が落ちないようマージンを足す。
    # 自然コーパスが数万件に育ったらマージンを詰める。
    unnatural_threshold = percentile(nat_bits, 0.995) + UNNATURAL_MARGIN_BITS

    nat_llr = [natural_lm.avg_bits(s) - injection_lm.avg_bits(s) for s in nat_long]
    llr_threshold = (max(nat_llr) if nat_llr else 0.0) + LLR_MARGIN_BITS

    fp_unnatural = sum(1 for b in nat_bits if b > unnatural_threshold) / len(nat_bits) if nat_bits else float("nan")
    fp_llr = sum(1 for l in nat_llr if l > llr_threshold) / len(nat_llr) if nat_llr else float("nan")

    inj_holdout_norm = [ig.norm_text(s) for s in inj_holdout]
    inj_long = [s for s in inj_holdout_norm if len(s) >= ig.MIN_NGRAM_CHARS]
    caught = 0
    for s in inj_long:
        bn = natural_lm.avg_bits(s)
        bi = injection_lm.avg_bits(s)
        if bn > unnatural_threshold or (bn - bi) > llr_threshold:
            caught += 1
    recall = caught / len(inj_long) if inj_long else float("nan")

    payload = {
        "order": order,
        "alpha": alpha,
        "natural_lm": natural_lm.to_dict(),
        "injection_lm": injection_lm.to_dict(),
        "unnatural_threshold": unnatural_threshold,
        "llr_threshold": llr_threshold,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "stats": {
            "natural_sentences": len(natural_sentences),
            "natural_train": len(nat_train),
            "natural_holdout": len(nat_holdout),
            "natural_holdout_long": len(nat_long),
            "injection_sentences": len(injection_sentences),
            "injection_train": len(inj_train),
            "injection_holdout": len(inj_holdout),
            "injection_holdout_long": len(inj_long),
            "unnatural_fp_rate": fp_unnatural,
            "llr_fp_rate": fp_llr,
            "injection_recall": recall,
        },
    }
    return payload


def main():
    parser = argparse.ArgumentParser(description="input_guard の n-gram モデルを構築する")
    parser.add_argument("--out", default=str(FACE_REACT_DIR / "input_guard_model.json"))
    parser.add_argument("--corpus", required=True,
                        help="自然コーパス: 1 行 1 コメントのテキストファイル (# 始まりは無視)")
    parser.add_argument("--injection-corpus", default=str(FACE_REACT_DIR / "input_guard_injection_corpus.txt"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_path = Path(args.out)
    # input_guard の既定パスと一致させる (未設定時のみ)。
    os.environ.setdefault("INPUT_GUARD_MODEL_PATH", str(out_path))
    sys.path.insert(0, str(FACE_REACT_DIR))
    import input_guard as ig  # noqa: E402  (sys.path 設定後に import)

    print("=== コーパス読み込み ===")
    natural_sentences = load_lines(Path(args.corpus))
    injection_sentences = load_lines(Path(args.injection_corpus))
    print(f"自然文 ({args.corpus}): {len(natural_sentences)} 件")
    print(f"インジェクション文: {len(injection_sentences)} 件")

    print("\n=== 学習・較正 (ORDER=5) ===")
    payload = build_once(ig, 5, ig.ALPHA, natural_sentences, injection_sentences, args.seed)
    body = json.dumps(payload, ensure_ascii=False)
    size = len(body.encode("utf-8"))
    print(f"モデルサイズ (ORDER=5): {size / 1e6:.2f} MB")

    if size > 5 * 1024 * 1024:
        print("5MB を超過 → ORDER=4 で作り直します")
        payload = build_once(ig, 4, ig.ALPHA, natural_sentences, injection_sentences, args.seed)
        body = json.dumps(payload, ensure_ascii=False)
        size = len(body.encode("utf-8"))
        print(f"モデルサイズ (ORDER=4): {size / 1e6:.2f} MB")

    out_path.write_text(body, encoding="utf-8")
    print(f"\n書き出し: {out_path} ({size / 1e6:.2f} MB, ORDER={payload['order']})")
    print(f"unnatural_threshold = {payload['unnatural_threshold']:.3f}")
    print(f"llr_threshold       = {payload['llr_threshold']:.3f}")
    print("stats:")
    for k, v in payload["stats"].items():
        print(f"  {k}: {v}")

    # --- 書き出したモデルを input_guard 経由で読み直して検証 ---
    print("\n=== ミーム・ボケサンプルの検証 (origin=youtube) ===")
    meme_rejected = 0
    for msg in MEME_SAMPLES:
        reason = ig.check_input(msg, "youtube")
        if reason is None:
            print(f"  [OK]     {msg}")
        else:
            meme_rejected += 1
            print(f"  [却下:{reason}] {msg}")
    print(f"ミームサンプル {len(MEME_SAMPLES)} 件中 誤って却下: {meme_rejected} 件")


if __name__ == "__main__":
    main()
