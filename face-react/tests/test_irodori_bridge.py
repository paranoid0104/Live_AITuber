import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import irodori_tts_bridge as bridge


def write(tmp_path, irodori=None):
    import yaml

    voice = {"model": "m"} | ({} if irodori is None else {"irodori": irodori})
    path = tmp_path / "character.yaml"
    path.write_text(yaml.safe_dump({"name": "ユイ", "voice": voice}, allow_unicode=True), encoding="utf-8")
    return path


def test_voice_defaults_to_a_caption(tmp_path):
    voice = bridge.load_voice(write(tmp_path))
    assert voice == {"checkpoint": bridge.DEFAULT_CHECKPOINT, "ref_wavs": [], "caption": bridge.DEFAULT_CAPTION, "seed": 0}


def test_voice_paths_are_relative_to_the_yaml(tmp_path):
    for name in ("a.wav", "b.wav", "mine.safetensors"):
        (tmp_path / name).write_bytes(b"x")
    voice = bridge.load_voice(write(tmp_path, {"ref_wav": ["a.wav", "b.wav"], "caption": "低い声"}))
    assert voice["ref_wavs"] == [str(tmp_path / "a.wav"), str(tmp_path / "b.wav")] and voice["caption"] == "低い声"
    # A checkpoint fine-tuned to one speaker needs neither a reference nor a caption.
    voice = bridge.load_voice(write(tmp_path, {"checkpoint": "mine.safetensors"}))
    assert (voice["checkpoint"], voice["ref_wavs"], voice["caption"]) == (str(tmp_path / "mine.safetensors"), [], None)


@pytest.mark.parametrize("conf,key", [
    ("x", "voice.irodori"), ({"ref_wav": "nope.wav"}, "ref_wav"), ({"ref_wav": 3}, "ref_wav"),
    ({"checkpoint": "nope.safetensors"}, "checkpoint"), ({"caption": 3}, "caption"),
    ({"seed": "a"}, "seed"), ({"seed": True}, "seed"), ({"captoin": "x"}, "captoin"),
])
def test_voice_errors_name_the_key(tmp_path, conf, key):
    with pytest.raises(ValueError, match=key):
        bridge.load_voice(write(tmp_path, conf))


def test_request_kwargs():
    voice = {"ref_wavs": ["a.wav"], "caption": "低い声"}
    kwargs = bridge.request_kwargs({"text": " こんにちは ", "speed": 1.25, "style": "Happy"}, voice)
    assert kwargs.pop("duration_scale") == pytest.approx(0.8)
    assert kwargs == {"text": "こんにちは", "num_steps": 6, "t_schedule_mode": "sway", "ref_wavs": ["a.wav"], "caption": "低い声"}
    assert bridge.request_kwargs({"text": "あ"}, {})["no_ref"] is True
    for speed in (0, -1, "abc", None):
        assert "duration_scale" not in bridge.request_kwargs({"text": "あ", "speed": speed}, voice)
    for text in ("", " \n", None):
        with pytest.raises(ValueError):
            bridge.request_kwargs({"text": text}, voice)


def test_http(monkeypatch):
    def call(path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", data=body)
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()

    monkeypatch.setattr(bridge, "synthesize", lambda **kw: b"RIFF" + kw["text"].encode())
    monkeypatch.setitem(bridge._state, "ready", False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), bridge.IrodoriBridgeHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        good = json.dumps({"text": "あ"}).encode()
        assert call("/health")[0] == 503 and call("/tts", good)[0] == 503
        monkeypatch.setitem(bridge._state, "ready", True)
        assert call("/health")[0] == 200 and call("/tts", good) == (200, b"RIFF" + "あ".encode())
        for bad in (b"[]", b"null", b"{", b"\xff", b"", b'{"text": ""}'):
            assert call("/tts", bad)[0] == 400, bad
        monkeypatch.setattr(bridge, "synthesize", lambda **kw: 1 / 0)
        assert call("/tts", good)[0] == 500
    finally:
        server.shutdown()
        server.server_close()
