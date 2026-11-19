import base64
import re
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from character_config import FaceCharacterConfigError, load_face_character, reserved_viewer_names  # noqa: E402

_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="
)


def write_char(d: Path, **overrides) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "face.png").write_bytes(_PNG)
    data = {"name": "ユイ", "image": "face.png"} | overrides
    p = d / "character.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return p


def test_loads_voice_and_image(tmp_path):
    fc = load_face_character(write_char(tmp_path, name="ユイ", voice={"model": "yui_sbv2", "style_map": {"joy": "Happy"}}))
    assert fc.voice_model == "yui_sbv2" and fc.style_map == {"joy": "Happy"} and fc.image.exists()
    assert fc.reading == "ユイ" and fc.speaker_id == 0


def test_reserved_names_only_character(tmp_path):
    fc = load_face_character(write_char(tmp_path, name="ユイ", voice={"model": "m"}))
    assert reserved_viewer_names(fc) == ("ユイ",)


def test_relative_image_resolves_from_yaml_dir_with_spaces_and_japanese(tmp_path):
    fc = load_face_character(write_char(tmp_path / "日本語 フォルダ", voice={"model": "m"}))
    assert fc.image.is_absolute() and fc.image.exists()


def test_style_map_null_style_allowed(tmp_path):
    fc = load_face_character(write_char(tmp_path, voice={"model": "m", "style_map": {"anger": None}}))
    assert fc.style_map == {"anger": None}


@pytest.mark.parametrize(
    "broken,key",
    [
        ({"name": ""}, "name"),
        ({"image": "nope.png"}, "image"),
        ({"voice": {}}, "voice.model"),
        ({"voice": {"model": "m", "speaker_id": "x"}}, "voice.speaker_id"),
        ({"voice": {"model": "m", "style_map": {"joyful": "A"}}}, "voice.style_map.joyful"),
        ({"voice": {"model": "m", "style_map": {"joy": 3}}}, "voice.style_map.joy"),
    ],
)
def test_errors_name_the_key(tmp_path, broken, key):
    with pytest.raises(FaceCharacterConfigError, match=re.escape(key)):
        load_face_character(write_char(tmp_path, **({"name": "ユイ", "voice": {"model": "m"}} | broken)))


def test_missing_file_and_non_mapping(tmp_path):
    with pytest.raises(FaceCharacterConfigError, match="character.yaml"):
        load_face_character(tmp_path / "character.yaml")
    p = write_char(tmp_path, voice={"model": "m"})
    p.write_text("- a\n", encoding="utf-8")
    with pytest.raises(FaceCharacterConfigError, match="mapping"):
        load_face_character(p)
