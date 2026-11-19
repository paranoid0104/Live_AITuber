import base64
from pathlib import Path

import yaml

_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="
)


def write_char(d: Path, **overrides) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "face.png").write_bytes(_PNG)
    (d / "persona.md").write_text("persona", encoding="utf-8")
    data = {"name": "ユイ", "image": "face.png", "persona": "persona.md"} | overrides
    p = d / "character.yaml"
    p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return p
