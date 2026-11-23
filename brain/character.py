from dataclasses import dataclass
from pathlib import Path

import yaml


class CharacterConfigError(ValueError):
    """character.yaml is invalid; the message names the offending key."""


@dataclass(frozen=True)
class Voice:
    model: str
    speaker_id: int
    style_map: dict[str, str | None]


@dataclass(frozen=True)
class Character:
    name: str
    call_names: tuple[str, ...]
    reading: str
    first_person: str
    image: Path
    persona_text: str
    voice: Voice
    persona_path: Path | None = None

    def is_called(self, text: str) -> bool:
        return any(n in text for n in self.call_names)


def _path(base: Path, data: dict, key: str) -> Path:
    v = data.get(key)
    if not v or not isinstance(v, str):
        raise CharacterConfigError(f"{key}: required (path relative to character.yaml)")
    p = (base / v).resolve()
    if not p.is_file():
        raise CharacterConfigError(f"{key}: file not found: {p}")
    return p


def _str(data: dict, key: str, default: str) -> str:
    v = data.get(key)
    if v is None or v == "":
        return default
    if not isinstance(v, str):
        raise CharacterConfigError(f"{key}: must be a string")
    return v


def load_character(path: Path) -> Character:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CharacterConfigError(f"{path.name}: file not found: {path}") from None
    except (yaml.YAMLError, UnicodeDecodeError) as e:
        raise CharacterConfigError(f"{path.name}: invalid YAML: {e}") from None
    if not isinstance(data, dict):
        raise CharacterConfigError(f"{path.name}: top level must be a mapping")
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise CharacterConfigError("name: required and must not be empty")
    base = path.parent
    image = _path(base, data, "image")
    persona = _path(base, data, "persona")
    voice = data.get("voice")
    if voice is not None and not isinstance(voice, dict):
        raise CharacterConfigError("voice: must be a mapping")
    model = voice.get("model") if voice else None
    if not isinstance(model, str) or not model:
        raise CharacterConfigError("voice.model: required")
    sid = voice.get("speaker_id", 0)
    if isinstance(sid, bool) or not isinstance(sid, int):
        raise CharacterConfigError("voice.speaker_id: must be an integer")
    style_map = voice.get("style_map")
    if style_map is None:
        style_map = {}
    if not isinstance(style_map, dict):
        raise CharacterConfigError("voice.style_map: must be a mapping")
    raw = data.get("call_names")
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise CharacterConfigError("call_names: must be a list")
    call_names = tuple(str(n) for n in raw if n) or (name,)
    try:
        persona_text = persona.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise CharacterConfigError(f"persona: {persona.name} is not valid UTF-8: {e}") from None
    return Character(
        name=name,
        call_names=call_names,
        reading=_str(data, "reading", name),
        first_person=_str(data, "first_person", "わたし"),
        image=image,
        persona_text=persona_text,
        voice=Voice(model, sid, dict(style_map)),
        persona_path=persona,
    )
