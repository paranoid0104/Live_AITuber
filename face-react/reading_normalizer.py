"""TTS 読み正規化モジュール。

手動読み辞書 (config_store.apply_tts_reading_dictionary) の後段で動く
決定的な読み正規化の 2 レイヤーを提供する:

* Layer B (先に適用): 英単語 → カタカナ。
  alkana 辞書 → 頭字語ルール (2-6 連続大文字を 1 文字ずつ) → g2p_en の
  ARPABET 音素をカタカナへ手書きマッピング、の順にフォールバック。
  数字には触らない (pyopenjtalk が正しく読むため)。
* Layer A (後に適用): 漢字の読み解決。
  SudachiPy (full 辞書, C 分割) で形態素解析し、(a) 固有名詞、または
  (b) pyopenjtalk の単語単体読みと Sudachi の reading_form() が食い違う
  形態素だけをカタカナ読みに置換する。pyopenjtalk が一致する語は
  アクセント処理を保つためそのまま残す。

変換イベントは将来の承認キュー機能のために
tts_reading_suggestions.jsonl へ 1 行 JSON で追記する (プロセス内で
同一語は 1 回のみ)。書き込み失敗は握りつぶし、正規化自体は決して
例外を外に出さない。

依存 (sudachipy / sudachidict_full / alkana / g2p_en) はすべて防御的に
import する。欠けている場合は NORMALIZER_AVAILABLE = False となり、
normalize_reading() は恒等関数として振る舞う。
"""

import contextlib
import io
import json
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path

# config_store.py の TTS_READING_SUGGESTIONS_PATH と同じ環境変数を見る
# (両者は同じファイルを指す想定: 片方だけ差し替えて食い違うのを防ぐ)。
SUGGESTIONS_PATH = Path(
    os.environ.get(
        "TTS_READING_SUGGESTIONS_PATH",
        str(Path(__file__).with_name("tts_reading_suggestions.jsonl")),
    )
)

# --- 防御的 import ------------------------------------------------------------
# sudachipy + alkana + g2p_en が全部そろって初めて有効化する。
# (g2p_en の G2p インスタンス生成は重いので遅延するが、import 自体はここで確認する)
NORMALIZER_AVAILABLE = False
_IMPORT_ERROR: Exception | None = None
_SUDACHI_TOKENIZER = None
def _import_g2p_en():
    """g2p_en を import する。

    g2p_en は import 時に NLTK データ (averaged_perceptron_tagger / cmudict) の
    存在チェックに失敗すると毎回ネットワークダウンロードを試みる
    (NLTK 3.10 の Windows バグで zip の find が常に失敗するため)。
    展開済みデータがあるなら download を一時的に no-op にして
    起動遅延とノイズを避ける。
    """
    import nltk

    data_ready = True
    try:
        nltk.data.find("taggers/averaged_perceptron_tagger")
        nltk.data.find("corpora/cmudict")
    except LookupError:
        data_ready = False
    if not data_ready:
        import g2p_en
        return g2p_en
    original_download = nltk.download
    nltk.download = lambda *args, **kwargs: True
    try:
        import g2p_en
    finally:
        nltk.download = original_download
    return g2p_en


try:
    import alkana
    _g2p_en_module = _import_g2p_en()
    from sudachipy import dictionary as _sudachi_dictionary
    from sudachipy import tokenizer as _sudachi_tokenizer

    # Tokenizer はモジュール import 時に 1 回だけ生成する (full 辞書ロードは重い)。
    _SUDACHI_SPLIT_MODE = _sudachi_tokenizer.Tokenizer.SplitMode.C
    _SUDACHI_TOKENIZER = _sudachi_dictionary.Dictionary(dict="full").create(mode=_SUDACHI_SPLIT_MODE)
    NORMALIZER_AVAILABLE = True
except Exception as _normalizer_import_exc:  # noqa: F841 - 診断用に保持
    _IMPORT_ERROR = _normalizer_import_exc
    alkana = None
    _g2p_en_module = None

# pyopenjtalk は chatbot_api.py:104-107 と同じパターンで防御的に import。
# 無い場合は Layer A の固有名詞ルールのみ適用される。
try:
    import pyopenjtalk
except Exception:
    pyopenjtalk = None


# --- 正規表現 (モジュールレベルでコンパイル) ----------------------------------
_ASCII_WORD_RE = re.compile(r"[A-Za-z][A-Za-z']*")
# CJK 統合漢字 + 拡張 A + 互換漢字 + 々
_KANJI_RE = re.compile(r"[㐀-鿿豈-﫿々]")
_STRESS_DIGIT_RE = re.compile(r"\d")
_ARPABET_RE = re.compile(r"[A-Z]+\d?$")
_KANA_NOISE_RE = re.compile(r"[’'・、。\s]")
_LONG_MARK_RUN_RE = re.compile(r"ー+")


# --- 頭字語: 1 文字ずつのカタカナ ---------------------------------------------
_LETTER_KANA = {
    "A": "エー", "B": "ビー", "C": "シー", "D": "ディー", "E": "イー",
    "F": "エフ", "G": "ジー", "H": "エイチ", "I": "アイ", "J": "ジェー",
    "K": "ケー", "L": "エル", "M": "エム", "N": "エヌ", "O": "オー",
    "P": "ピー", "Q": "キュー", "R": "アール", "S": "エス", "T": "ティー",
    "U": "ユー", "V": "ブイ", "W": "ダブリュー", "X": "エックス",
    "Y": "ワイ", "Z": "ゼット",
}


# --- ARPABET → カタカナ手書きマッピング ---------------------------------------
# 母音: (ア/イ/ウ/エ/オ段クラス, 後置文字)。ER はアー、二重母音はアイ/エイ/オー等。
_ARPABET_VOWELS = {
    "AA": ("a", ""), "AE": ("a", ""), "AH": ("a", ""), "AO": ("o", ""),
    "AW": ("a", "ウ"), "AY": ("a", "イ"), "EH": ("e", ""), "ER": ("a", "ー"),
    "EY": ("e", "イ"), "IH": ("i", ""), "IY": ("i", "ー"), "OW": ("o", "ー"),
    "OY": ("o", "イ"), "UH": ("u", ""), "UW": ("u", "ー"),
}
# 子音 × 母音段 → カナ (子音無しは素の母音行)。
_ARPABET_CONS = {
    "":   {"a": "ア", "i": "イ", "u": "ウ", "e": "エ", "o": "オ"},
    "B":  {"a": "バ", "i": "ビ", "u": "ブ", "e": "ベ", "o": "ボ"},
    "CH": {"a": "チャ", "i": "チ", "u": "チュ", "e": "チェ", "o": "チョ"},
    "D":  {"a": "ダ", "i": "ディ", "u": "ドゥ", "e": "デ", "o": "ド"},
    "DH": {"a": "ザ", "i": "ジ", "u": "ズ", "e": "ゼ", "o": "ゾ"},
    "F":  {"a": "ファ", "i": "フィ", "u": "フ", "e": "フェ", "o": "フォ"},
    "G":  {"a": "ガ", "i": "ギ", "u": "グ", "e": "ゲ", "o": "ゴ"},
    "HH": {"a": "ハ", "i": "ヒ", "u": "フ", "e": "ヘ", "o": "ホ"},
    "JH": {"a": "ジャ", "i": "ジ", "u": "ジュ", "e": "ジェ", "o": "ジョ"},
    "K":  {"a": "カ", "i": "キ", "u": "ク", "e": "ケ", "o": "コ"},
    "L":  {"a": "ラ", "i": "リ", "u": "ル", "e": "レ", "o": "ロ"},
    "M":  {"a": "マ", "i": "ミ", "u": "ム", "e": "メ", "o": "モ"},
    "N":  {"a": "ナ", "i": "ニ", "u": "ヌ", "e": "ネ", "o": "ノ"},
    "NG": {"a": "ンガ", "i": "ンギ", "u": "ング", "e": "ンゲ", "o": "ンゴ"},
    "P":  {"a": "パ", "i": "ピ", "u": "プ", "e": "ペ", "o": "ポ"},
    "R":  {"a": "ラ", "i": "リ", "u": "ル", "e": "レ", "o": "ロ"},
    "S":  {"a": "サ", "i": "シ", "u": "ス", "e": "セ", "o": "ソ"},
    "SH": {"a": "シャ", "i": "シ", "u": "シュ", "e": "シェ", "o": "ショ"},
    "T":  {"a": "タ", "i": "ティ", "u": "トゥ", "e": "テ", "o": "ト"},
    "TH": {"a": "サ", "i": "シ", "u": "ス", "e": "セ", "o": "ソ"},
    "V":  {"a": "バ", "i": "ビ", "u": "ブ", "e": "ベ", "o": "ボ"},
    "W":  {"a": "ワ", "i": "ウィ", "u": "ウ", "e": "ウェ", "o": "ウォ"},
    "Y":  {"a": "ヤ", "i": "イ", "u": "ユ", "e": "イェ", "o": "ヨ"},
    "Z":  {"a": "ザ", "i": "ジ", "u": "ズ", "e": "ゼ", "o": "ゾ"},
    "ZH": {"a": "ジャ", "i": "ジ", "u": "ジュ", "e": "ジェ", "o": "ジョ"},
}
# 末尾 (後続母音なし) の子音: 原則ウ段、T→ト / D→ド / N,NG→ン / M→ム 等。
_ARPABET_TRAILING = {
    "B": "ブ", "CH": "チ", "D": "ド", "DH": "ズ", "F": "フ", "G": "グ",
    "HH": "", "JH": "ジ", "K": "ク", "L": "ル", "M": "ム", "N": "ン",
    "NG": "ン", "P": "プ", "R": "ル", "S": "ス", "SH": "シュ", "T": "ト",
    "TH": "ス", "V": "ブ", "W": "ウ", "Y": "", "Z": "ズ", "ZH": "ジュ",
}
# 拗音 (子音+Y+母音): _ARPABET_CONS[cons]["i"] + 小書き。
_SMALL_Y = {"a": "ャ", "i": "", "u": "ュ", "e": "ェ", "o": "ョ"}


# --- 変換ログ (承認キュー用 JSONL) --------------------------------------------
_LOGGED_WORDS: set[str] = set()
_LOG_LOCK = threading.Lock()


def _log_suggestion(word: str, reading: str, method: str) -> None:
    """変換イベントを JSONL に追記する。同一語はプロセス内 1 回のみ。失敗は無視。"""
    try:
        with _LOG_LOCK:
            if word in _LOGGED_WORDS:
                return
            _LOGGED_WORDS.add(word)
            entry = {
                "word": word,
                "reading": reading,
                "method": method,
                "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            }
            with open(SUGGESTIONS_PATH, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass


# --- Layer B: 英語 → カタカナ ---------------------------------------------------
_G2P_INSTANCE = None  # None=未生成 / False=生成失敗 / それ以外=G2p


def _get_g2p():
    """g2p_en.G2p を遅延生成してキャッシュする (初回はモデルロードで数秒かかる)。

    NLTK 3.10 の Windows バグで初期化時に無害な download 警告が出るため、
    生成中だけ stdout/stderr を黙らせる。生成失敗は False を記憶して再試行しない。
    """
    global _G2P_INSTANCE
    if _G2P_INSTANCE is None:
        if _g2p_en_module is None:
            _G2P_INSTANCE = False
        else:
            try:
                with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                    _G2P_INSTANCE = _g2p_en_module.G2p()
            except Exception:
                _G2P_INSTANCE = False
    return _G2P_INSTANCE or None


def _phonemes_to_kana(phonemes: list[str]) -> str | None:
    """ARPABET 音素列をカタカナへ変換する。未知音素があれば None (変換失敗)。"""
    cleaned = []
    for phoneme in phonemes:
        if not _ARPABET_RE.match(phoneme):
            continue  # 句読点・空白などは捨てる
        cleaned.append(_STRESS_DIGIT_RE.sub("", phoneme))
    if not cleaned:
        return None

    out: list[str] = []
    pending = ""  # 未消化の子音 ("K" / 拗音の "KY" など)
    for phoneme in cleaned:
        if phoneme in _ARPABET_VOWELS:
            vowel_class, suffix = _ARPABET_VOWELS[phoneme]
            if pending.endswith("Y") and len(pending) > 1:
                base_cons = pending[:-1]
                row = _ARPABET_CONS.get(base_cons)
                if row is None:
                    return None
                out.append(row["i"] + _SMALL_Y[vowel_class] + suffix)
            else:
                row = _ARPABET_CONS.get(pending)
                if row is None:
                    return None
                out.append(row[vowel_class] + suffix)
            pending = ""
        elif phoneme in _ARPABET_CONS and phoneme != "":
            if pending:
                if phoneme == "Y" and not pending.endswith("Y"):
                    pending += "Y"  # 拗音候補 (K Y UW → キュー)
                    continue
                # 子音が連続: 先行子音を確定させる。M/N は後続子音の前では「ン」。
                base = pending[:-1] if pending.endswith("Y") and len(pending) > 1 else pending
                trailing = "ン" if base in ("M", "N") else _ARPABET_TRAILING.get(base)
                if trailing is None:
                    return None
                out.append(trailing)
            pending = phoneme
        else:
            return None  # 未知音素
    if pending:
        base = pending[:-1] if pending.endswith("Y") and len(pending) > 1 else pending
        trailing = _ARPABET_TRAILING.get(base)
        if trailing is None:
            return None
        out.append(trailing)
    return "".join(out) or None


def _english_word_to_kana(word: str) -> tuple[str | None, str]:
    """英単語 1 語をカタカナへ。(変換結果 or None, method) を返す。"""
    # 1. alkana 辞書 (原形 / 小文字 / 先頭大文字の順に照会)
    if alkana is not None:
        for candidate in (word, word.lower(), word.capitalize()):
            kana = alkana.get_kana(candidate)
            if kana:
                return kana, "alkana"
    # 2. 頭字語: 2-6 連続大文字 → 1 文字ずつ
    if 2 <= len(word) <= 6 and word.isalpha() and word.isupper():
        return "".join(_LETTER_KANA[ch] for ch in word), "acronym"
    # 3. g2p_en フォールバック
    g2p = _get_g2p()
    if g2p is not None:
        try:
            kana = _phonemes_to_kana(g2p(word))
        except Exception:
            kana = None
        if kana:
            return kana, "g2p_en"
    return None, "unresolved"


def _convert_english(text: str) -> str:
    def _replace(match: re.Match) -> str:
        word = match.group(0)
        kana, method = _english_word_to_kana(word)
        if kana is None:
            _log_suggestion(word, "", "unresolved")
            return word
        _log_suggestion(word, kana, method)
        return kana

    return _ASCII_WORD_RE.sub(_replace, text)


# --- Layer A: 漢字読み解決 ------------------------------------------------------
_HIRA_TO_KATA = str.maketrans({chr(cp): chr(cp + 0x60) for cp in range(0x3041, 0x3097)})
# 長音ゆらぎ吸収用: オ段のあとの「ウ」、エ段のあとの「イ」は長音記号に寄せる。
_O_ROW_KANA = set("オコソトノホモヨロヲゴゾドボポョォ")
_E_ROW_KANA = set("エケセテネヘメレゲゼデベペェ")


def _kana_normalize(kana: str) -> str:
    """かな比較用の正規化。ヅ/ズ・ヂ/ジ同一視、長音・ポーズ記号のゆらぎを吸収する。"""
    kana = kana.translate(_HIRA_TO_KATA)
    kana = _KANA_NOISE_RE.sub("", kana)
    kana = kana.replace("ヅ", "ズ").replace("ヂ", "ジ")
    out: list[str] = []
    for char in kana:
        if out and char == "ウ" and out[-1] in _O_ROW_KANA:
            out.append("ー")
        elif out and char == "イ" and out[-1] in _E_ROW_KANA:
            out.append("ー")
        else:
            out.append(char)
    return _LONG_MARK_RUN_RE.sub("ー", "".join(out))


def _openjtalk_isolated_reading(surface: str) -> str:
    """pyopenjtalk の単語単体読み (run_frontend の pron 連結)。失敗時は空文字。"""
    if pyopenjtalk is None:
        return ""
    try:
        features = pyopenjtalk.run_frontend(surface)
    except Exception:
        return ""
    prons: list[str] = []
    for feature in features:
        if isinstance(feature, dict):
            pron = feature.get("pron") or ""
        else:
            # 古い pyopenjtalk はカンマ区切り文字列を返す (pron は 10 番目)
            parts = str(feature).split(",")
            pron = parts[9] if len(parts) > 9 else ""
        if pron and pron != "*":
            prons.append(pron)
    return "".join(prons)


def _normalize_kanji(text: str) -> str:
    if _SUDACHI_TOKENIZER is None:
        return text
    out: list[str] = []
    for morpheme in _SUDACHI_TOKENIZER.tokenize(text):
        surface = morpheme.surface()
        if not _KANJI_RE.search(surface):
            out.append(surface)
            continue
        reading = morpheme.reading_form()
        if not reading or reading == surface:
            out.append(surface)
            continue
        is_proper_noun = "固有名詞" in morpheme.part_of_speech()
        replace = is_proper_noun
        if not replace and pyopenjtalk is not None:
            isolated = _openjtalk_isolated_reading(surface)
            # pyopenjtalk が一致する語はアクセント処理を保つため触らない
            if isolated and _kana_normalize(isolated) != _kana_normalize(reading):
                replace = True
        if replace:
            _log_suggestion(surface, reading, "sudachi")
            out.append(reading)
        else:
            out.append(surface)
    return "".join(out)


# --- 公開 API -------------------------------------------------------------------
def normalize_reading(text: str) -> str:
    """英語→カタカナ (Layer B) → 漢字読み解決 (Layer A) の順で正規化する。

    依存が欠けている (NORMALIZER_AVAILABLE=False) 場合や内部エラー時は
    入力をそのまま返す。TTS パイプラインを絶対に落とさない。
    """
    if not NORMALIZER_AVAILABLE or not text:
        return text
    try:
        converted = _convert_english(text)
        return _normalize_kanji(converted)
    except Exception:
        return text
