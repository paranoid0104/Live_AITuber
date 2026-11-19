import re

import pytest

from brain.character import CharacterConfigError, load_character
from brain.tests.conftest import write_char


def test_loads_minimal(tmp_path):
    c = load_character(write_char(tmp_path, name="ユイ", voice={"model": "m"}))
    assert c.name == "ユイ" and c.call_names == ("ユイ",) and c.reading == "ユイ"
    assert c.first_person == "わたし" and c.voice.speaker_id == 0 and c.voice.style_map == {}
    assert c.persona_text == "persona"


def test_relative_paths_resolve_from_yaml_dir(tmp_path):
    c = load_character(write_char(tmp_path / "日本語 フォルダ", name="ユイ", voice={"model": "m"}))
    assert c.image.is_absolute() and c.image.exists()


def test_call_names_list_drops_empty_and_falls_back(tmp_path):
    c = load_character(write_char(tmp_path, voice={"model": "m"}, call_names=["a", "", "b"]))
    assert c.call_names == ("a", "b")
    c = load_character(write_char(tmp_path, voice={"model": "m"}, call_names=[""]))
    assert c.call_names == ("ユイ",)


def test_not_a_mapping(tmp_path):
    p = write_char(tmp_path, voice={"model": "m"})
    p.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(CharacterConfigError, match="character.yaml"):
        load_character(p)


@pytest.mark.parametrize("broken,key", [({"name": ""}, "name"), ({"image": "nope.png"}, "image"),
                                        ({"persona": "nope.md"}, "persona"), ({"voice": {}}, "voice.model")])
def test_errors_name_the_key(tmp_path, broken, key):
    with pytest.raises(CharacterConfigError, match=re.escape(key)):
        load_character(write_char(tmp_path, **({"name": "ユイ", "voice": {"model": "m"}} | broken)))


def test_missing_voice(tmp_path):
    with pytest.raises(CharacterConfigError, match="voice.model"):
        load_character(write_char(tmp_path))


@pytest.mark.parametrize("name,text,expected", [("ユ", "ユさんこんにちは", True), ("ユイ+", "ユイ+ちゃん", True),
                                                 ("ユイ", "こんにちは", False)])
def test_is_called_plain_substring(tmp_path, name, text, expected):
    c = load_character(write_char(tmp_path, name=name, voice={"model": "m"}))
    assert c.is_called(text) is expected


@pytest.mark.parametrize("extra,key", [
    ({"voice": {"model": "m", "speaker_id": "abc"}}, "voice.speaker_id"),
    ({"voice": {"model": "m", "speaker_id": [1]}}, "voice.speaker_id"),
    ({"voice": {"model": "m", "speaker_id": True}}, "voice.speaker_id"),
    ({"voice": {"model": "m", "style_map": ["a"]}}, "voice.style_map"),
    ({"voice": {"model": "m", "style_map": "a"}}, "voice.style_map"),
    ({"voice": "x"}, "voice"),
    ({"voice": {"model": "m"}, "reading": 123}, "reading"),
    ({"voice": {"model": "m"}, "first_person": 123}, "first_person"),
    ({"voice": {"model": "m"}, "call_names": "ユイ"}, "call_names"),
])
def test_malformed_values(tmp_path, extra, key):
    with pytest.raises(CharacterConfigError, match=re.escape(key)):
        load_character(write_char(tmp_path, **extra))


def test_yaml_syntax_error(tmp_path):
    p = write_char(tmp_path, voice={"model": "m"})
    p.write_text("name: [unclosed", encoding="utf-8")
    with pytest.raises(CharacterConfigError, match="character.yaml"):
        load_character(p)


def test_missing_yaml(tmp_path):
    with pytest.raises(CharacterConfigError, match="character.yaml"):
        load_character(tmp_path / "character.yaml")


def test_non_utf8_persona(tmp_path):
    p = write_char(tmp_path, name="ユイ", voice={"model": "m"})
    (p.parent / "persona.md").write_bytes("こんにちは".encode("cp932"))
    with pytest.raises(CharacterConfigError, match="persona"):
        load_character(p)
