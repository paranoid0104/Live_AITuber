"""Lip-sync: text -> viseme units -> per-frame mouth-parameter timeline.

Extracted from chatbot_api.py. Owns the Japanese phoneme/kana viseme mapping,
bilabial-closure detection, and the viseme timeline builder. Depends only on
config_store (the shared VISEME_PRESETS table) and pyopenjtalk; it
imports nothing from chatbot_api, so the dependency direction stays one-way
(chatbot_api -> lipsync -> config_store).

The emotion-scaled +-0.1 mouth jitter was removed on 2026-09-22 (Nagato's request).
"""

import math

from config_store import VISEME_PRESETS, resolve_viseme_presets

try:
    import pyopenjtalk
except Exception:
    pyopenjtalk = None


IDLE_NORMAL_MOUTH_PARAMS = {"aaa": 0.0, "eee": 0.0, "woo": 0.0}


VOWEL_TO_VISEME = {
    "a": "あ",
    "i": "い",
    "u": "う",
    "e": "え",
    "o": "お",
    "N": "ん",
}
VOWEL_PHONEMES = set("aiueo")
SILENCE_PHONEMES = {"N", "pau", "sil"}
BILABIAL_PHONEMES = {"m", "p", "b"}
BILABIAL_PHONEME_PREFIXES = ("m", "p", "b")
BILABIAL_KANA = set("まみむめもばびぶべぼぱぴぷぺぽマミムメモバビブベボパピプペポ")
BILABIAL_M_CLOSURE_MS = 45.0
BILABIAL_PB_CLOSURE_MS = 40.0
SOKUON_BILABIAL_CLOSURE_MS = 50.0
# Velar nasal [ŋ] (N before k/g) and word-final/pre-pause [ɴ] keep the mouth half-open
# toward 'あ' instead of the closed bilabial-style 'ん'. 0.0 = closed 'ん', 1.0 = full 'あ'.
VELAR_PHONEMES = {"k", "g"}
VELAR_PHONEME_PREFIXES = ("k", "g")
VELAR_KANA = set("かきくけこがぎぐげごカキクケコガギグゲゴ")
NASAL_BOUNDARY_KANA = set("、。,.!?！？ 　\n\t")
NASAL_OPEN_BLEND = 0.6


KANA_VISEME = {
    **dict.fromkeys("あかさたなはまやらわがざだばぱぁゃアカサタナハマヤラワガザダバパァャ", "あ"),
    **dict.fromkeys("いきしちにひみりぎじぢびぴぃイキシチニヒミリギジヂビピィ", "い"),
    **dict.fromkeys("うくすつぬふむゆるぐずづぶぷぅゅヴウクスツヌフムユルグズヅブプゥュ", "う"),
    **dict.fromkeys("えけせてねへめれげぜでべぺぇエケセテネヘメレゲゼデベペェ", "え"),
    **dict.fromkeys("おこそとのほもよろをごぞどぼぽぉょオコソトノホモヨロヲゴゾドボポォョ", "お"),
    **dict.fromkeys("んンっッ、。,.!?！？ 　\n\t", "ん"),
}


def is_bilabial_phoneme(phone: str | None) -> bool:
    if not phone or phone in SILENCE_PHONEMES:
        return False
    return phone in BILABIAL_PHONEMES or phone.startswith(BILABIAL_PHONEME_PREFIXES)


def is_velar_phoneme(phone: str | None) -> bool:
    if not phone or phone in SILENCE_PHONEMES:
        return False
    return phone in VELAR_PHONEMES or phone.startswith(VELAR_PHONEME_PREFIXES)


def is_open_nasal_phoneme_context(next_phone: str | None) -> bool:
    # 'N' renders half-open (toward 'あ') when velar [ŋ] (before k/g) or word-final /
    # pre-pause [ɴ]; otherwise it stays the closed 'ん' (e.g. before m/p/b, t/d/n, vowels).
    if next_phone is None or next_phone in ("pau", "sil"):
        return True
    return is_velar_phoneme(next_phone)


def bilabial_closure_source(phone: str | None) -> tuple[str, float]:
    if phone and phone.startswith("m"):
        return "bilabial_m", BILABIAL_M_CLOSURE_MS
    return "bilabial_pb", BILABIAL_PB_CLOSURE_MS


def bilabial_kana_closure_source(char: str | None) -> tuple[str, float]:
    if char in set("まみむめもマミムメモ"):
        return "bilabial_m", BILABIAL_M_CLOSURE_MS
    return "bilabial_pb", BILABIAL_PB_CLOSURE_MS


def make_viseme_unit(name: str, source: str = "vowel", closure_ms: float | None = None) -> dict:
    unit = {"name": name, "source": source}
    if closure_ms is not None:
        unit["closure_ms"] = float(closure_ms)
    return unit


def add_viseme_unit(units: list[dict], name: str, source: str = "vowel", closure_ms: float | None = None) -> None:
    units.append(make_viseme_unit(name=name, source=source, closure_ms=closure_ms))


def add_bilabial_closure_unit(units: list[dict], source: str, closure_ms: float) -> None:
    if units and units[-1]["name"] == "ん":
        return
    add_viseme_unit(units, "ん", source=source, closure_ms=closure_ms)


def smootherstep(value: float) -> float:
    x = max(0.0, min(1.0, float(value)))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


def extract_viseme_units_from_text(text: str, reading: str | None = None) -> list[dict]:
    source = reading or text
    if pyopenjtalk is not None and reading is None:
        try:
            phones = pyopenjtalk.g2p(text).split()
            units: list[dict] = []
            for index, phone in enumerate(phones):
                next_phone = phones[index + 1] if index + 1 < len(phones) else None
                if phone in SILENCE_PHONEMES:
                    if phone == "N" and is_open_nasal_phoneme_context(next_phone):
                        add_viseme_unit(units, "ん", source="nasal_open")
                    else:
                        add_viseme_unit(units, "ん", source="nasal" if phone == "N" else "silence")
                elif is_bilabial_phoneme(phone):
                    source_name, closure_ms = bilabial_closure_source(phone)
                    add_bilabial_closure_unit(units, source_name, closure_ms)
                elif phone == "cl" and is_bilabial_phoneme(next_phone):
                    add_bilabial_closure_unit(units, "sokuon_bilabial", SOKUON_BILABIAL_CLOSURE_MS)
                elif phone in VOWEL_PHONEMES:
                    add_viseme_unit(units, VOWEL_TO_VISEME[phone])
            if units:
                return units
        except Exception:
            pass

    units: list[dict] = []
    previous = "ん"
    source_chars = list(source)
    for index, char in enumerate(source_chars):
        if char == "ー":
            add_viseme_unit(units, previous, source="vowel")
            continue
        next_char = source_chars[index + 1] if index + 1 < len(source_chars) else None
        if char in "っッ" and next_char in BILABIAL_KANA:
            add_bilabial_closure_unit(units, "sokuon_bilabial", SOKUON_BILABIAL_CLOSURE_MS)
            previous = "ん"
            continue
        if char in BILABIAL_KANA:
            source_name, closure_ms = bilabial_kana_closure_source(char)
            add_bilabial_closure_unit(units, source_name, closure_ms)
        if char in "んン":
            if next_char is None or next_char in VELAR_KANA or next_char in NASAL_BOUNDARY_KANA:
                add_viseme_unit(units, "ん", source="nasal_open")
            else:
                add_viseme_unit(units, "ん", source="nasal")
            previous = "ん"
            continue
        viseme = KANA_VISEME.get(char)
        if viseme is None:
            continue
        if viseme == "ん":
            # 句読点・空白由来の ん は「挿入されたポーズ」なので silence とラベルする
            # (音素パスの pau/sil と同じ扱い)。っッ 由来は nasal のまま。これにより
            # build_viseme_timeline(close_tail=False) が文末の挿入 ん だけを除去できる。
            source_name = "silence" if char in NASAL_BOUNDARY_KANA else "nasal"
        else:
            source_name = "vowel"
        add_viseme_unit(units, viseme, source=source_name)
        previous = viseme
    if units:
        return units
    return [make_viseme_unit("ん", source="nasal")]


def extract_visemes_from_text(text: str, reading: str | None = None) -> list[str]:
    return [unit["name"] for unit in extract_viseme_units_from_text(text=text, reading=reading)]


def build_viseme_timeline(
    text: str,
    duration_ms: float,
    reading: str | None = None,
    fps: float = 20,
    emotion: str | None = None,
    close_tail: bool = True,
) -> list[dict]:
    presets = resolve_viseme_presets(emotion)
    viseme_units = extract_viseme_units_from_text(text=text, reading=reading)
    if not close_tail:
        # 発話文の最後には ん を挿入しない (2026-08-25 運用判断): 文末の句読点/ポーズ由来
        # (source="silence") の ん を取り除く。単語末の実 ん (nasal) や文中のポーズは残す。
        # 口を閉じる遷移は発話終了後の idle 復帰ブレンド (blend_idle_from_speech) に任せる。
        while viseme_units and viseme_units[-1]["name"] == "ん" and viseme_units[-1].get("source") == "silence":
            viseme_units.pop()
        if not viseme_units:
            viseme_units = [make_viseme_unit("ん", source="nasal")]
    frame_ms = 1000 / fps
    # 文末の ん (口を閉じる tail) の長さ。2026-09-21 運用判断で半分に (旧: 上限 120ms / 音声長の 8%)。
    tail_ms = min(60.0, max(frame_ms, duration_ms * 0.04))
    active_ms = max(frame_ms, duration_ms - tail_ms)
    timeline_units = build_timeline_units(viseme_units, presets)
    fixed_closure_ms = sum(float(unit.get("closure_ms") or 0.0) for unit in timeline_units)
    normal_units = [unit for unit in timeline_units if not unit.get("closure_ms")]
    normal_slot_ms = max(frame_ms, (active_ms - fixed_closure_ms) / max(1, len(normal_units)))
    timeline: list[dict] = []

    if len(timeline_units) == 1:
        timeline.append(
            {
                "index": 0,
                "viseme": timeline_units[0]["name"],
                "start_ms": 0.0,
                "end_ms": round(active_ms, 2),
                "params": timeline_units[0]["params"],
            }
        )
    else:
        segments: list[dict] = []
        cursor_ms = 0.0
        for unit in timeline_units:
            segment_ms = float(unit.get("closure_ms") or normal_slot_ms)
            segments.append(
                {
                    "unit": unit,
                    "start_ms": cursor_ms,
                    "end_ms": min(active_ms, cursor_ms + segment_ms),
                    "duration_ms": segment_ms,
                }
            )
            cursor_ms += segment_ms
        if segments and segments[-1]["end_ms"] < active_ms:
            segments[-1]["end_ms"] = active_ms
            segments[-1]["duration_ms"] = max(frame_ms, segments[-1]["end_ms"] - segments[-1]["start_ms"])
        frame_count = max(1, int(math.ceil(active_ms / frame_ms)))
        for frame_index in range(frame_count):
            start_ms = frame_index * frame_ms
            end_ms = min(active_ms, (frame_index + 1) * frame_ms)
            if start_ms >= active_ms:
                break
            sample_ms = min(active_ms - 0.001, (start_ms + end_ms) * 0.5)
            segment_index = len(segments) - 1
            for index, segment in enumerate(segments):
                if segment["start_ms"] <= sample_ms < segment["end_ms"]:
                    segment_index = index
                    break
            segment = segments[segment_index]
            left_unit = segment["unit"]
            right_unit = segments[min(segment_index + 1, len(segments) - 1)]["unit"]
            segment_duration = max(1.0, segment["end_ms"] - segment["start_ms"])
            if segment_index < len(segments) - 1:
                alpha = smootherstep((sample_ms - segment["start_ms"]) / segment_duration)
            else:
                alpha = 0.0
                right_unit = left_unit
            params = (
                left_unit["params"]
                if right_unit is left_unit or alpha <= 0.0
                else lerp_params(left_unit["params"], right_unit["params"], alpha)
            )
            viseme_name = (
                left_unit["name"]
                if right_unit is left_unit or alpha <= 0.0
                else f"{left_unit['name']}-{right_unit['name']}@{alpha:.2f}"
            )
            timeline.append(
                {
                    "index": frame_index,
                    "viseme": viseme_name,
                    "start_ms": round(start_ms, 2),
                    "end_ms": round(end_ms, 2),
                    "params": params,
                }
            )

    if close_tail:
        tail_viseme, tail_params = "ん", presets["ん"]
    else:
        # 文末に ん を足さず、最後のビセメの口形を duration まで保持する。
        tail_viseme, tail_params = timeline_units[-1]["name"], timeline_units[-1]["params"]
    timeline.append(
        {
            "index": len(timeline),
            "viseme": tail_viseme,
            "start_ms": round(active_ms, 2),
            "end_ms": round(duration_ms, 2),
            "params": tail_params,
        }
    )
    return timeline


def build_audio_only_timeline(duration_ms: float) -> list[dict]:
    return [
        {
            "index": 0,
            "viseme": "audio-only",
            "start_ms": 0.0,
            "end_ms": round(duration_ms, 2),
            "params": dict(IDLE_NORMAL_MOUTH_PARAMS),
        }
    ]


def sync_time_to_session_fps(t: float, fps: float) -> float:
    return max(0.0, t)


def build_timeline_units(
    visemes: list[str] | list[dict], presets: dict[str, dict[str, float]] | None = None,
) -> list[dict]:
    active_presets = presets if presets is not None else VISEME_PRESETS
    units: list[dict] = []
    for item in visemes:
        if isinstance(item, dict):
            unit = dict(item)
            name = unit["name"]
        else:
            name = item
            unit = {"name": name, "source": "vowel"}
        if unit.get("source") == "nasal_open":
            unit["params"] = nasal_open_params(active_presets)
        else:
            unit["params"] = active_presets[name]
        units.append(unit)
    return units


def lerp_params(left: dict, right: dict, alpha: float) -> dict:
    keys = set(left) | set(right)
    return {
        key: round(float(left.get(key, 0.0)) + (float(right.get(key, 0.0)) - float(left.get(key, 0.0))) * alpha, 3)
        for key in keys
    }


def nasal_open_params(presets: dict[str, dict[str, float]] | None = None) -> dict:
    # Half-open nasal toward '\u3042' (velar [\u014b] / word-final [\u0274]); derived from the current presets.
    active_presets = presets if presets is not None else VISEME_PRESETS
    return lerp_params(active_presets["\u3093"], active_presets["\u3042"], NASAL_OPEN_BLEND)


def should_use_idle_avatar_for_viseme(viseme: str) -> bool:
    return False


def params_at_time(timeline: list[dict], t_ms: float) -> dict:
    return dict(timeline_item_at_time(timeline, t_ms)["params"])


def timeline_item_at_time(timeline: list[dict], t_ms: float) -> dict:
    selected = timeline[-1]
    for item in timeline:
        if item["start_ms"] <= t_ms < item["end_ms"]:
            selected = item
            break
    return selected
