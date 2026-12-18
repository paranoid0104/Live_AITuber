from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from brain.character import Character

_EMOTIONS = ["joy", "sadness", "anger", "anger_serious", "surprise", "fear",
             "curiosity", "embarrassment"]

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "response": {"type": "string"},
        "input_polarity": {"type": "string", "enum": ["positive", "neutral", "negative", "aggressive"]},
        "emotion": {
            "type": "object",
            "properties": {
                "primary": {"type": "string", "enum": [*_EMOTIONS, "neutral"]},
                "intensity": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "secondary": {"type": ["string", "null"], "enum": [*_EMOTIONS, None]},
                "secondary_intensity": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            },
            # OpenAI strict mode requires every property in required
            "required": ["primary", "intensity", "secondary", "secondary_intensity"],
            "additionalProperties": False,
        },
        "event_summary": {"type": "string"},
    },
    "required": ["response", "input_polarity", "emotion", "event_summary"],
    "additionalProperties": False,
}

_DIR = Path(__file__).with_name("prompts")


@dataclass
class Turn:
    speaker: str
    user: str
    assistant: str


def _system(character: Character) -> str:
    """Identical on every turn: providers cache the prompt only up to the first byte that changed."""
    text = (_DIR / "system.md").read_text(encoding="utf-8")
    text = text.replace("{json_format}", (_DIR / "json_format.md").read_text(encoding="utf-8"))
    for key, val in (
        ("{name}", character.name),
        ("{reading}", character.reading),
        ("{first_person}", character.first_person),
    ):
        text = text.replace(key, str(val))
    # persona last: its content is never re-expanded
    return text.replace("{persona}", character.persona_text)


def _messages(character: Character, emotion: dict, history: Sequence[Turn], last: str) -> list[dict]:
    msgs = [{"role": "system", "content": _system(character)}]
    for t in history:
        msgs.append({"role": "user", "content": f"{t.speaker}: {t.user}"})
        msgs.append({"role": "assistant", "content": t.assistant})
    # The state changes every turn, so it goes into the last message, after everything cacheable.
    state = (f"[今の状態] 感情: {emotion['primary_emotion']} (強さ {emotion['intensity']:.2f}) / "
             f"モード: {emotion['mode']} ({emotion['mode_description']})")
    return [*msgs, {"role": "user", "content": f"{state}\n\n{last}"}]


def build_messages(character: Character, emotion: dict, history: Sequence[Turn],
                   speaker: str, message: str) -> list[dict]:
    return _messages(character, emotion, history, f"{speaker}: {message}")


def build_idle_messages(character: Character, emotion: dict, history: Sequence[Turn]) -> list[dict]:
    idle = f"コメントが来ていない。{character.name}として、persona の話題から 1 つ選んで短い独り言を 1〜2 文で言う"
    return _messages(character, emotion, history, idle)
