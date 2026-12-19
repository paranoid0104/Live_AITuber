"""Persisted text-dictionary config for the speech pipeline.

Owns the two on-disk JSON dictionaries the chat/TTS text pipeline depends on:

* the TTS reading-substitution dictionary (source -> reading), and
* the prohibited (NG word) terms list.

Both are mtime-cached. Extracted verbatim from chatbot_api.py to pull the
self-contained, safety-relevant text-dictionary I/O out of the monolith. This
module holds no avatar / animation / emotion state, so it can be imported and
unit-tested in isolation.

Path overrides come from the ``TTS_READING_DICTIONARY_PATH`` and
``PROHIBITED_TERMS_DICTIONARY_PATH`` env vars (same as before). Note:
``find_prohibited_term`` stays in chatbot_api because it also depends on the
speech-text cleaning helpers there; it consumes ``load_prohibited_terms_dictionary``
and ``normalize_prohibited_term`` from here.
"""

import json
import os
import re
import time
import unicodedata
from pathlib import Path

# Settings changed in the browser are saved here, next to the character's pictures.
SETTINGS_DIR = Path(__file__).resolve().parent.parent / "characters"
SETTINGS_DIR.mkdir(exist_ok=True)


def settings_source(path: Path) -> Path:
    """The file to read: the saved one, or the default shipped with face-react until something is saved."""
    if path.parent == SETTINGS_DIR and not path.exists():
        return Path(__file__).with_name(path.name)
    return path


# --- Viseme presets (mouth shapes) ------------------------------------------
# The canonical mouth-shape parameter table, persisted to viseme_presets.json
# and mutated in place by the PUT /speech/viseme_presets route. Shared by
# reference with lipsync.py (timeline building) and chatbot_api (routes).
# Direct per-keypoint offset params (yp{N}_{axis}), added alongside the
# original aaa/eee/woo/smile params. All default to 0.0, so existing presets
# are unaffected.
KP_OFFSET_PARAM_KEYS = ("yp3_X", "yp7_X", "yp7_Y", "yp14_X", "yp14_Z", "yp19_Z")
_KP_OFFSET_ZEROS = {key: 0.0 for key in KP_OFFSET_PARAM_KEYS}

VISEME_PRESETS = {
    "あ": {"aaa": 0.0, "eee": 0.0, "woo": 0.0, "smile": 0.0, **_KP_OFFSET_ZEROS},
    "い": {"aaa": -30.0, "eee": -3.0, "woo": -2.0, "smile": 0.0, **_KP_OFFSET_ZEROS},
    "う": {"aaa": 0.0, "eee": -10.0, "woo": 12.0, "smile": 0.0, **_KP_OFFSET_ZEROS},
    "え": {"aaa": -12.0, "eee": 3.0, "woo": 10.0, "smile": 0.0, **_KP_OFFSET_ZEROS},
    "お": {"aaa": -30.0, "eee": -8.0, "woo": 11.0, "smile": 0.0, **_KP_OFFSET_ZEROS},
    "ん": {"aaa": -30.0, "eee": -8.0, "woo": -12.0, "smile": 0.0, **_KP_OFFSET_ZEROS},
}
VISEME_ORDER = ["あ", "い", "う", "え", "お", "ん"]
LIPSYNC_PRESET_PARAM_KEYS = ("aaa", "eee", "woo", "smile", *KP_OFFSET_PARAM_KEYS)
LIPSYNC_PARAM_LIMITS = {
    "aaa": (-30.0, 120.0),
    "eee": (-20.0, 20.0),
    "woo": (-20.0, 20.0),
    "smile": (-1.0, 1.0),
    **{key: (-20.0, 20.0) for key in KP_OFFSET_PARAM_KEYS},
    # 顎の奥行きだけは大きく開ける表現で 20 だと足りない。
    "yp14_Z": (-20.0, 50.0),
}
VISEME_PRESETS_PATH = SETTINGS_DIR / "viseme_presets.json"

# Plutchik's 8 basic emotions, in the same canonical order as EMOTION_IDLE_PROFILES
# (chatbot_api.py). Each may have its own viseme table in VISEME_PRESETS_BY_EMOTION;
# emotions without an entry fall back to VISEME_PRESETS (the default table).
PLUTCHIK_EMOTIONS = ("joy", "sadness", "anger", "disgust", "surprise", "fear", "trust", "anticipation")
VISEME_PRESETS_BY_EMOTION: dict[str, dict[str, dict[str, float]]] = {}


def clamp_lipsync_preset_value(key: str, value: float) -> float:
    low, high = LIPSYNC_PARAM_LIMITS[key]
    return max(low, min(high, float(value)))


def normalize_viseme_presets(
    raw_presets: dict, fallback: dict[str, dict[str, float]] | None = None,
) -> dict[str, dict[str, float]]:
    fallback_presets = fallback if fallback is not None else VISEME_PRESETS
    normalized: dict[str, dict[str, float]] = {}
    for viseme in VISEME_ORDER:
        raw_params = raw_presets.get(viseme, {}) if isinstance(raw_presets, dict) else {}
        current_params = fallback_presets[viseme]
        normalized[viseme] = {
            key: round(
                clamp_lipsync_preset_value(
                    key,
                    raw_params.get(key, current_params[key]) if isinstance(raw_params, dict) else current_params[key],
                ),
                3,
            )
            for key in LIPSYNC_PRESET_PARAM_KEYS
        }
    return normalized


def resolve_viseme_presets(emotion: str | None) -> dict[str, dict[str, float]]:
    if emotion and emotion in VISEME_PRESETS_BY_EMOTION:
        return VISEME_PRESETS_BY_EMOTION[emotion]
    return VISEME_PRESETS


def load_saved_viseme_presets() -> None:
    source = settings_source(VISEME_PRESETS_PATH)
    if not source.exists():
        return
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
        presets = raw.get("visemes", raw) if isinstance(raw, dict) else {}
        VISEME_PRESETS.update(normalize_viseme_presets(presets))
        emotion_presets = raw.get("emotions", {}) if isinstance(raw, dict) else {}
        VISEME_PRESETS_BY_EMOTION.clear()
        if isinstance(emotion_presets, dict):
            for emotion in PLUTCHIK_EMOTIONS:
                table = emotion_presets.get(emotion)
                if isinstance(table, dict):
                    VISEME_PRESETS_BY_EMOTION[emotion] = normalize_viseme_presets(table, fallback=VISEME_PRESETS)
    except Exception as exc:
        print(f"Failed to load viseme presets from {source}: {exc}")


def save_viseme_presets(
    presets: dict[str, dict[str, float]],
    emotion_presets: dict[str, dict[str, dict[str, float]]] | None = None,
) -> None:
    VISEME_PRESETS_PATH.write_text(
        json.dumps(
            {"visemes": presets, "emotions": emotion_presets or {}},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


load_saved_viseme_presets()


# --- TTS reading dictionary -------------------------------------------------
TTS_READING_DICTIONARY_PATH = Path(
    os.environ.get(
        "TTS_READING_DICTIONARY_PATH",
        str(SETTINGS_DIR / "tts_reading_dictionary.json"),
    )
)
_TTS_READING_DICTIONARY_CACHE: tuple[float | None, list[tuple[str, str]]] | None = None

# --- TTS reading suggestions (approval queue) -------------------------------
# reading_normalizer.py appends conversion events (word/reading/method/ts) here.
# This module reads the log, aggregates to the latest entry per word, and
# excludes words already resolved (present in the manual dictionary, or
# explicitly rejected via the ignore list).
TTS_READING_SUGGESTIONS_PATH = Path(
    os.environ.get(
        "TTS_READING_SUGGESTIONS_PATH",
        str(Path(__file__).with_name("tts_reading_suggestions.jsonl")),
    )
)
TTS_READING_IGNORE_PATH = Path(
    os.environ.get(
        "TTS_READING_IGNORE_PATH",
        str(SETTINGS_DIR / "tts_reading_ignore.json"),
    )
)
_TTS_READING_IGNORE_CACHE: tuple[float | None, list[str]] | None = None


# --- Prohibited (NG) terms --------------------------------------------------
PROHIBITED_TERMS_DICTIONARY_PATH = Path(
    os.environ.get(
        "PROHIBITED_TERMS_DICTIONARY_PATH",
        str(SETTINGS_DIR / "prohibited_terms_dictionary.json"),
    )
)
PROHIBITED_TERMS_REPLY = "それは禁則事項です♪"
# NGワードに当たった時、上の固定文言を喋り終えてから再生する顔アクション (face_actions.FACE_ACTIONS のキー)。
PROHIBITED_TERMS_ACTION = "action_wink"
_PROHIBITED_TERMS_DICTIONARY_CACHE: tuple[float | None, list[str]] | None = None


def _read_reading_entries(path: Path) -> list[tuple[str, str]]:
    """{"表記": "読み"} の JSON を、表記の長い順の (表記, 読み) リストにする。壊れた JSON は正規表現で拾う。"""
    dictionary_text = path.read_text(encoding="utf-8-sig")
    try:
        raw_dictionary = json.loads(dictionary_text)
    except Exception:
        raw_dictionary = {
            match.group(1): match.group(2)
            for match in re.finditer(r'"([^"]+)"\s*:\s*"([^"]+)"', dictionary_text)
        }

    if not isinstance(raw_dictionary, dict):
        raw_dictionary = {}

    entries = [
        (str(source).strip(), str(reading).strip())
        for source, reading in raw_dictionary.items()
        if str(source).strip() and str(reading).strip()
    ]
    entries.sort(key=lambda item: len(item[0]), reverse=True)
    return entries


def load_tts_reading_dictionary() -> list[tuple[str, str]]:
    global _TTS_READING_DICTIONARY_CACHE
    try:
        mtime = settings_source(TTS_READING_DICTIONARY_PATH).stat().st_mtime
    except FileNotFoundError:
        if _TTS_READING_DICTIONARY_CACHE is None or _TTS_READING_DICTIONARY_CACHE[0] is not None:
            _TTS_READING_DICTIONARY_CACHE = (None, [])
        return _TTS_READING_DICTIONARY_CACHE[1]

    if _TTS_READING_DICTIONARY_CACHE and _TTS_READING_DICTIONARY_CACHE[0] == mtime:
        return _TTS_READING_DICTIONARY_CACHE[1]

    entries = _read_reading_entries(settings_source(TTS_READING_DICTIONARY_PATH))
    _TTS_READING_DICTIONARY_CACHE = (mtime, entries)
    return entries


def apply_tts_reading_dictionary(text: str) -> str:
    converted = text
    for source, reading in load_tts_reading_dictionary():
        converted = converted.replace(source, reading)
    return converted


def tts_reading_dictionary_payload() -> dict:
    return {
        "path": str(TTS_READING_DICTIONARY_PATH),
        "entries": {source: reading for source, reading in load_tts_reading_dictionary()},
    }


def save_tts_reading_dictionary(entries: dict[str, str]) -> dict:
    global _TTS_READING_DICTIONARY_CACHE
    cleaned_entries = {
        str(source).strip(): str(reading).strip()
        for source, reading in entries.items()
        if str(source).strip() and str(reading).strip()
    }
    TTS_READING_DICTIONARY_PATH.write_text(
        json.dumps(cleaned_entries, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _TTS_READING_DICTIONARY_CACHE = None
    return tts_reading_dictionary_payload()


def load_tts_reading_ignore() -> list[str]:
    """却下済み (今後提案しない) 単語のリストを読む。壊れたファイルは空扱い。"""
    global _TTS_READING_IGNORE_CACHE
    try:
        mtime = TTS_READING_IGNORE_PATH.stat().st_mtime
    except FileNotFoundError:
        if _TTS_READING_IGNORE_CACHE is None or _TTS_READING_IGNORE_CACHE[0] is not None:
            _TTS_READING_IGNORE_CACHE = (None, [])
        return _TTS_READING_IGNORE_CACHE[1]

    if _TTS_READING_IGNORE_CACHE and _TTS_READING_IGNORE_CACHE[0] == mtime:
        return _TTS_READING_IGNORE_CACHE[1]

    try:
        raw = json.loads(TTS_READING_IGNORE_PATH.read_text(encoding="utf-8-sig"))
    except Exception:
        raw = []
    if not isinstance(raw, list):
        raw = []

    words = sorted({str(word).strip() for word in raw if str(word).strip()})
    _TTS_READING_IGNORE_CACHE = (mtime, words)
    return words


def add_tts_reading_ignore(word: str) -> list[str]:
    """単語を却下リストへ追加して永続化する (既にあれば何もしない)。"""
    global _TTS_READING_IGNORE_CACHE
    word = str(word).strip()
    words = set(load_tts_reading_ignore())
    if word:
        words.add(word)
    sorted_words = sorted(words)
    TTS_READING_IGNORE_PATH.write_text(
        json.dumps(sorted_words, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _TTS_READING_IGNORE_CACHE = None
    return sorted_words


def load_tts_reading_suggestions() -> list[dict]:
    """tts_reading_suggestions.jsonl を読み、語ごとに最新イベントへ集約する。

    既に手動辞書に登録済み、または却下リストに入っている語は除外する。
    壊れた行は無視する (1 行ずつ防御的に JSON パースする)。新しい順に返す。
    """
    try:
        raw_text = TTS_READING_SUGGESTIONS_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []

    latest_by_word: dict[str, dict] = {}
    for line in raw_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except Exception:
            continue
        if not isinstance(entry, dict):
            continue
        word = str(entry.get("word", "")).strip()
        if not word:
            continue
        latest_by_word[word] = {
            "word": word,
            "reading": str(entry.get("reading", "")),
            "method": str(entry.get("method", "")),
            "ts": str(entry.get("ts", "")),
        }

    dictionary_keys = {source for source, _ in load_tts_reading_dictionary()}
    ignored_words = set(load_tts_reading_ignore())
    suggestions = [
        item
        for word, item in latest_by_word.items()
        if word not in dictionary_keys and word not in ignored_words
    ]
    suggestions.sort(key=lambda item: item["ts"], reverse=True)
    return suggestions


def resolve_tts_reading_suggestion(word: str, reading: str, action: str) -> list[dict]:
    """提案を承認 (手動辞書へマージ) または却下 (却下リストへ追加) する。

    jsonl に該当語が存在しなくても (=ログにない語を手動で解決する場合でも)
    動作する。戻り値は解決後の最新提案リスト。
    """
    word = str(word).strip()
    reading = str(reading).strip()
    if action == "approve":
        if not word or not reading:
            raise ValueError("approve requires a non-empty word and reading")
        entries = dict(load_tts_reading_dictionary())
        entries[word] = reading
        save_tts_reading_dictionary(entries)
    elif action == "reject":
        if not word:
            raise ValueError("reject requires a non-empty word")
        add_tts_reading_ignore(word)
    else:
        raise ValueError(f"unknown action: {action!r}")
    return load_tts_reading_suggestions()


def normalize_prohibited_term(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip().casefold()


def load_prohibited_terms_dictionary() -> list[str]:
    global _PROHIBITED_TERMS_DICTIONARY_CACHE
    try:
        mtime = settings_source(PROHIBITED_TERMS_DICTIONARY_PATH).stat().st_mtime
    except FileNotFoundError:
        if _PROHIBITED_TERMS_DICTIONARY_CACHE is None or _PROHIBITED_TERMS_DICTIONARY_CACHE[0] is not None:
            _PROHIBITED_TERMS_DICTIONARY_CACHE = (None, [])
        return _PROHIBITED_TERMS_DICTIONARY_CACHE[1]

    if _PROHIBITED_TERMS_DICTIONARY_CACHE and _PROHIBITED_TERMS_DICTIONARY_CACHE[0] == mtime:
        return _PROHIBITED_TERMS_DICTIONARY_CACHE[1]

    dictionary_text = settings_source(PROHIBITED_TERMS_DICTIONARY_PATH).read_text(encoding="utf-8-sig")
    try:
        raw_dictionary = json.loads(dictionary_text)
    except Exception:
        raw_dictionary = []

    if isinstance(raw_dictionary, dict):
        raw_terms = raw_dictionary.keys()
    elif isinstance(raw_dictionary, list):
        raw_terms = raw_dictionary
    else:
        raw_terms = []

    terms = sorted(
        {
            str(term).strip()
            for term in raw_terms
            if str(term).strip()
        },
        key=len,
        reverse=True,
    )
    _PROHIBITED_TERMS_DICTIONARY_CACHE = (mtime, terms)
    return terms


def prohibited_terms_dictionary_payload() -> dict:
    return {
        "path": str(PROHIBITED_TERMS_DICTIONARY_PATH),
        "terms": load_prohibited_terms_dictionary(),
        "reply": PROHIBITED_TERMS_REPLY,
    }


def save_prohibited_terms_dictionary(terms: list[str]) -> dict:
    global _PROHIBITED_TERMS_DICTIONARY_CACHE
    cleaned_terms = sorted(
        {
            str(term).strip()
            for term in terms
            if str(term).strip()
        },
        key=len,
        reverse=True,
    )
    PROHIBITED_TERMS_DICTIONARY_PATH.write_text(
        json.dumps(cleaned_terms, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    _PROHIBITED_TERMS_DICTIONARY_CACHE = None
    return prohibited_terms_dictionary_payload()


# --- Emotion TTS style ------------------------------------------------------
# Maps the brain's emotion/mode to Style-Bert-VITS2 style / style_weight.
# The model name and style_map come from the character (character.yaml) and are
# set once at startup with configure_emotion_tts_style(); nothing is persisted.
DEFAULT_EMOTION_TTS_STYLE_CONFIG: dict = {
    "enabled": True,
    "model_name": None,
    "speaker_id": 0,
    "style_map": {},
    "mode_override": {},
    "weight": {"base": 0.6, "per_intensity": 0.9, "max": 2.0},
}
_EMOTION_TTS_STYLE: dict = dict(DEFAULT_EMOTION_TTS_STYLE_CONFIG)


def configure_emotion_tts_style(
    model_name: str | None, style_map: dict[str, str | None], speaker_id: int = 0
) -> dict:
    """Set the TTS model and the emotion -> style table from the character. Returns the active config."""
    global _EMOTION_TTS_STYLE
    _EMOTION_TTS_STYLE = {
        **DEFAULT_EMOTION_TTS_STYLE_CONFIG,
        "model_name": model_name,
        "speaker_id": speaker_id,
        "style_map": dict(style_map),
    }
    return _EMOTION_TTS_STYLE


def load_emotion_tts_style_config() -> dict:
    return _EMOTION_TTS_STYLE
