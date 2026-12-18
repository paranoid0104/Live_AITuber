import pytest

from brain.character import load_character
from brain.emotion_engine import EmotionEngine
from brain.prompt import RESPONSE_SCHEMA, Turn, build_idle_messages, build_messages
from brain.tests.conftest import write_char


_VOICE = {"model": "m", "speaker_id": 0}


@pytest.fixture
def char(tmp_path):
    return load_character(write_char(tmp_path, voice=_VOICE))


@pytest.fixture
def char_with_braces(tmp_path):
    (tmp_path / "persona.md").write_text("話す {name} {} {persona} {json_format}", encoding="utf-8")
    return load_character(write_char(tmp_path, voice=_VOICE))


_PLACEHOLDERS = ["{name}", "{first_person}", "{reading}", "{persona}", "{emotion_primary}",
                 "{emotion_intensity}", "{mode}", "{mode_description}", "{json_format}"]


def _assert_filled(content, persona):
    rest = content.replace(persona, "") if persona else content
    for ph in _PLACEHOLDERS:
        assert ph not in rest


def _emo():
    return EmotionEngine().get_state_for_prompt()


def test_name_and_persona_in_system(char):
    msgs = build_messages(char, _emo(), [], "視聴者A", "こんにちは")
    assert msgs[0]["role"] == "system" and "ユイ" in msgs[0]["content"] and char.persona_text in msgs[0]["content"]
    _assert_filled(msgs[0]["content"], char.persona_text)
    assert msgs[-1]["role"] == "user" and msgs[-1]["content"].endswith("\n\n視聴者A: こんにちは")


def test_persona_with_braces_does_not_break(char_with_braces):
    msgs = build_messages(char_with_braces, _emo(), [], "A", "x")
    assert char_with_braces.persona_text in msgs[0]["content"]
    _assert_filled(msgs[0]["content"], char_with_braces.persona_text)


def test_history_order(char):
    h = [Turn("A", "1", "r1"), Turn("B", "2", "r2")]
    msgs = build_messages(char, _emo(), h, "C", "3")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[1]["content"] == "A: 1" and msgs[2]["content"] == "r1"


def test_only_the_last_message_changes_with_the_state(char):
    joy = {"primary_emotion": "joy", "intensity": 0.5, "mode": "normal", "mode_description": "d1"}
    sad = {"primary_emotion": "sadness", "intensity": 0.31, "mode": "low", "mode_description": "d2"}
    h = [Turn("A", "1", "r1"), Turn("B", "2", "r2")]
    before, after = build_messages(char, joy, h[:1], "B", "2"), build_messages(char, sad, h, "C", "3")
    # everything sent before, except its last message, starts the next request unchanged
    assert after[:len(before) - 1] == before[:-1]
    for word in ("sadness", "0.31", "low", "d2"):
        assert word in after[-1]["content"]


def test_idle_messages(char):
    msgs = build_idle_messages(char, _emo(), [Turn("A", "1", "r1")])
    assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "user"
    assert "ユイ" in msgs[-1]["content"]
    _assert_filled(msgs[0]["content"], char.persona_text)
    _assert_filled(msgs[-1]["content"], "")


def test_schema_emotion_enum():
    assert "anger_serious" in RESPONSE_SCHEMA["properties"]["emotion"]["properties"]["primary"]["enum"]
