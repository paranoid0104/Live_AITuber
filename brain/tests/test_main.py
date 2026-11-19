import pytest

from brain.__main__ import main
from brain.tests.conftest import write_char


def test_no_key_exits_1(tmp_path, capsys):
    ch = write_char(tmp_path, voice={"model": "m"})
    with pytest.raises(SystemExit) as e:
        main(["--character", str(ch)], env={}, run=lambda *a, **k: None)
    assert e.value.code == 1
    assert ".env に API キーを 1 つ以上書いてください" in capsys.readouterr().out


def test_bad_character_exits_1(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        main(["--character", str(tmp_path / "none.yaml")], env={"OPENAI_API_KEY": "x"}, run=lambda *a, **k: None)
    assert e.value.code == 1 and capsys.readouterr().out.strip()


def test_unavailable_provider_exits_1(tmp_path, capsys):
    ch = write_char(tmp_path, voice={"model": "m"})
    with pytest.raises(SystemExit) as e:
        main(["--character", str(ch), "--provider", "anthropic"], env={"OPENAI_API_KEY": "x"}, run=lambda *a, **k: None)
    assert e.value.code == 1 and "anthropic" in capsys.readouterr().out


def test_happy_path_runs_server(tmp_path):
    ch = write_char(tmp_path, voice={"model": "m"})
    calls = []
    main(["--character", str(ch), "--port", "9999"], env={"OPENAI_API_KEY": "x"},
         run=lambda app, **k: calls.append(k))
    assert calls == [{"host": "127.0.0.1", "port": 9999}]
