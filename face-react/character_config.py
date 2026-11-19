"""Read the parts of character.yaml that face-react needs (name, image, voice).

Same rules as the brain's loader: relative paths resolve from the yaml's
directory, and every error message names the offending key. Kept as a separate
implementation on purpose so face-react never imports the brain package.
"""
from dataclasses import dataclass
from pathlib import Path

import yaml

PLUTCHIK_LABELS = ("joy", "anger", "sadness", "surprise", "fear", "disgust", "anticipation", "trust")


class FaceCharacterConfigError(ValueError):
    """character.yaml is invalid; the message names the offending key."""


@dataclass(frozen=True)
class FaceCharacter:
    name: str
    reading: str
    image: Path
    voice_model: str
    speaker_id: int
    style_map: dict[str, str | None]


def reserved_viewer_names(character: FaceCharacter) -> tuple[str, ...]:
    """Names viewers may not register with /name (so nobody can impersonate the character)."""
    return (character.name,)


def load_face_character(path: Path) -> FaceCharacter:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FaceCharacterConfigError(f"{path.name}: file not found: {path}") from None
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise FaceCharacterConfigError(f"{path.name}: invalid YAML: {exc}") from None
    if not isinstance(data, dict):
        raise FaceCharacterConfigError(f"{path.name}: top level must be a mapping")

    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise FaceCharacterConfigError("name: required and must not be empty")

    reading = data.get("reading")
    if reading is None or reading == "":
        reading = name
    elif not isinstance(reading, str):
        raise FaceCharacterConfigError("reading: must be a string")

    image_value = data.get("image")
    if not image_value or not isinstance(image_value, str):
        raise FaceCharacterConfigError("image: required (path relative to character.yaml)")
    image = (path.parent / image_value).resolve()
    if not image.is_file():
        raise FaceCharacterConfigError(f"image: file not found: {image}")

    voice = data.get("voice")
    if voice is not None and not isinstance(voice, dict):
        raise FaceCharacterConfigError("voice: must be a mapping")
    voice = voice or {}
    model = voice.get("model")
    if not isinstance(model, str) or not model:
        raise FaceCharacterConfigError("voice.model: required")
    speaker_id = voice.get("speaker_id", 0)
    if isinstance(speaker_id, bool) or not isinstance(speaker_id, int):
        raise FaceCharacterConfigError("voice.speaker_id: must be an integer")

    style_map = voice.get("style_map")
    if style_map is None:
        style_map = {}
    if not isinstance(style_map, dict):
        raise FaceCharacterConfigError("voice.style_map: must be a mapping")
    for label, style in style_map.items():
        if label not in PLUTCHIK_LABELS:
            raise FaceCharacterConfigError(
                f"voice.style_map.{label}: unknown emotion label (use one of {', '.join(PLUTCHIK_LABELS)})"
            )
        if style is not None and not isinstance(style, str):
            raise FaceCharacterConfigError(f"voice.style_map.{label}: must be a style name or null")

    return FaceCharacter(name, reading, image, model, speaker_id, dict(style_map))
