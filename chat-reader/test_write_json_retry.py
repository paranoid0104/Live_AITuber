"""write_json / write_status の EINVAL リトライ動作のテスト。

Windows での git diff 等による status.json 一瞬 mmap (ERROR_USER_MAPPED_FILE)
再現用に、Path.write_text を monkeypatch して errno.EINVAL を疑似発生させる。
pytest 無しでも `python test_write_json_retry.py` で実行可能。
"""
from __future__ import annotations

import errno
import json
import sys
import tempfile
import time
from pathlib import Path

import youtube_chat_reader as ycr


def test_retries_then_succeeds(monkeypatch) -> None:
    calls = {"n": 0}
    real_write_text = Path.write_text

    def flaky_write_text(self, data, encoding=None):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise OSError(errno.EINVAL, "Invalid argument")
        return real_write_text(self, data, encoding=encoding)

    monkeypatch.setattr(Path, "write_text", flaky_write_text)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "status.json"
        payload = {"ok": True}
        ycr.write_json(path, payload)
        assert json.loads(path.read_text(encoding="utf-8")) == payload
        assert calls["n"] == 3


def test_raises_after_max_attempts(monkeypatch) -> None:
    def always_einval(self, data, encoding=None):
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(Path, "write_text", always_einval)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "status.json"
        try:
            ycr.write_json(path, {"ok": True})
        except OSError as exc:
            assert exc.errno == errno.EINVAL
        else:
            raise AssertionError("write_json did not raise after 5 attempts")


def test_write_status_swallows_oserror(monkeypatch) -> None:
    def always_einval(self, data, encoding=None):
        raise OSError(errno.EINVAL, "Invalid argument")

    monkeypatch.setattr(Path, "write_text", always_einval)
    monkeypatch.setattr(time, "sleep", lambda _s: None)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "status.json"
        ycr.write_status(path, {"ok": True})  # 例外を投げずに戻ってくること


class _FakeMonkeypatch:
    """pytest 無しでも動くよう、setattr/元に戻す処理だけを持つ簡易 monkeypatch。"""

    def __init__(self) -> None:
        self._restores: list[tuple[object, str, object]] = []

    def setattr(self, target, name, value) -> None:
        self._restores.append((target, name, getattr(target, name)))
        setattr(target, name, value)

    def undo(self) -> None:
        for target, name, old in reversed(self._restores):
            setattr(target, name, old)


def _run_as_script() -> None:
    for test_func in (
        test_retries_then_succeeds,
        test_raises_after_max_attempts,
        test_write_status_swallows_oserror,
    ):
        mp = _FakeMonkeypatch()
        try:
            test_func(mp)
        finally:
            mp.undo()
    print("OK")


if __name__ == "__main__":
    _run_as_script()
    sys.exit(0)
