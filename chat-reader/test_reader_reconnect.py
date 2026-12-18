"""youtube_chat_reader.run() の再接続ロジックのテスト (pytchat の hold_exception 挙動対策)。

pytchat を fake で差し替え、is_alive()==False (例外を握り込んでいるだけ、または
replay モード突入) を「配信終了」と誤判定せず再接続することを検証する。
pytest 無しでも `python test_reader_reconnect.py` で実行可能。
"""
from __future__ import annotations

import contextlib
import io
import json
import signal
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

try:
    import pytest
except ImportError:  # `python test_reader_reconnect.py` は pytest 無しで動かす
    pytest = SimpleNamespace(fixture=lambda **_kwargs: lambda func: func)

import youtube_chat_reader as ycr


def _no_network(url: str, user_agent: str = "") -> str:
    raise OSError(f"network is disabled in tests: {url}")


@pytest.fixture(autouse=True)
def _offline(monkeypatch) -> None:
    monkeypatch.setattr(ycr, "_get_html", _no_network)


class _FakeChatData:
    def __init__(self, items: list) -> None:
        self.items = items


class _FakeChat:
    """pytchat.core.pytchat.PytchatCore の最小限の互換フェイク。"""

    def __init__(self, batches, alive_after=None, held=None, replay=False) -> None:
        self._batches = list(batches)
        self._alive = True
        self._replay = replay
        self._held = held
        self._alive_after = alive_after
        self._get_calls = 0

    def get(self):
        self._get_calls += 1
        if self._alive_after is not None and self._get_calls >= self._alive_after:
            self._alive = False
            return _FakeChatData([])
        if self._batches:
            return _FakeChatData(self._batches.pop(0))
        self._alive = False
        return _FakeChatData([])

    def is_alive(self) -> bool:
        return self._alive

    def is_replay(self) -> bool:
        return self._replay

    def terminate(self) -> None:
        self._alive = False

    def raise_for_status(self) -> None:
        if self._held is not None:
            raise self._held


def _item(id_: str, message: str, timestamp: int = 4102444800000) -> SimpleNamespace:  # 既定は 2100 年 = 起動後
    return SimpleNamespace(
        id=id_,
        message=message,
        author=SimpleNamespace(name="viewer", channelId="UCxxx", imageUrl=""),
        elapsedTime="0:01",
        timestamp=timestamp,
    )


def _sleep_stub_raising_sigint_on(call_no: int, calls: dict) -> callable:
    def _sleep(_seconds: float) -> None:
        calls["n"] += 1
        if calls["n"] == call_no:
            signal.raise_signal(signal.SIGINT)
    return _sleep


def test_reconnect_on_swallowed_exception(monkeypatch) -> None:
    chat1 = _FakeChat(batches=[[_item("id1", "hello")]], held=ycr.pytchat.exceptions.NoContents("x"))
    chat2 = _FakeChat(batches=[[_item("id2", "world")], []])
    queue = [chat1, chat2]
    create_calls = {"n": 0}

    def fake_create(video_id=None, **kwargs):
        create_calls["n"] += 1
        return queue.pop(0)

    monkeypatch.setattr(ycr.pytchat, "create", fake_create)

    sleep_calls = {"n": 0}
    monkeypatch.setattr(ycr.time, "sleep", _sleep_stub_raising_sigint_on(4, sleep_calls))

    status_payloads: list[dict] = []
    real_write_status = ycr.write_status

    def recording_write_status(path, payload):
        status_payloads.append(payload)
        real_write_status(path, payload)

    monkeypatch.setattr(ycr, "write_status", recording_write_status)

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            rc = ycr.run("abcdefghijk", out_dir, poll_interval=0.1, quiet=True)

        assert rc == 0
        assert create_calls["n"] == 2

        log_path = out_dir / "comments_abcdefghijk.jsonl"
        lines = log_path.read_text(encoding="utf-8").splitlines()
        ids = {json.loads(line)["id"] for line in lines}
        assert ids == {"id1", "id2"}

        status = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
        assert status["state"] == "stopped"

        stderr_text = stderr_buf.getvalue()
        assert "reconnect #1/" in stderr_text

        assert any(
            p.get("reconnecting") == 1 and p.get("state") == "running"
            for p in status_payloads
        )


def test_gives_up_after_max_reconnects(monkeypatch) -> None:
    monkeypatch.setattr(ycr, "MAX_RECONNECTS", 2)

    create_calls = {"n": 0}

    def fake_create(video_id=None, **kwargs):
        create_calls["n"] += 1
        return _FakeChat(batches=[])  # 即死 (バッチ無し)

    monkeypatch.setattr(ycr.pytchat, "create", fake_create)
    monkeypatch.setattr(ycr.time, "sleep", lambda _s: None)

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        stderr_buf = io.StringIO()
        with contextlib.redirect_stderr(stderr_buf):
            rc = ycr.run("abcdefghijk", out_dir, poll_interval=0.1, quiet=True)

        assert rc == 0
        assert create_calls["n"] == 3  # 初回 + 再接続2回

        status = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
        assert status["state"] == "stopped"

        assert "giving up" in stderr_buf.getvalue()


def test_waits_for_live_when_channel_not_live_yet(monkeypatch) -> None:
    """配信前のチャンネル URL でも終了せず、/live ページが配信中になった時点の video_id を返す。"""
    pages = iter([None, None, "exampleVid1"])
    monkeypatch.setattr(ycr, "_resolve_channel_id", lambda text: "UCexample")
    monkeypatch.setattr(ycr, "_find_live_video_id", lambda channel_id: None)
    monkeypatch.setattr(ycr, "_live_video_id_from_page", lambda channel_id: next(pages))
    monkeypatch.setattr(ycr, "LIVE_WAIT_SEC", 0)
    with contextlib.redirect_stdout(io.StringIO()):
        assert ycr.extract_video_id("https://www.youtube.com/@example_channel/live") == "exampleVid1"


def test_follows_the_channel_when_the_live_stream_changes(monkeypatch) -> None:
    """配信を取り直して video_id が変わったら、古い配信が is_alive のままでも新しい方に乗り換える (2026-10-17 の不具合)。"""
    monkeypatch.setattr(ycr, "_resolve_channel_id", lambda text: "UCexample")
    monkeypatch.setattr(ycr, "_find_live_video_id", lambda channel_id: "oldVideo001")
    monkeypatch.setattr(ycr, "_is_live_now", lambda video_id: True)  # 起動時は古い方もまだ配信中扱い
    monkeypatch.setattr(ycr, "_live_video_id_from_page", lambda channel_id: "newVideo001")
    monkeypatch.setattr(ycr, "LIVE_RECHECK_SEC", 0)
    created: list[str] = []
    chats = {"oldVideo001": _FakeChat(batches=[[_item("a", "old stream")]]),
             "newVideo001": _FakeChat(batches=[[_item("b", "new stream")]])}

    def fake_create(video_id=None, **kwargs):
        created.append(video_id)
        return chats[video_id]

    monkeypatch.setattr(ycr.pytchat, "create", fake_create)
    sleep_calls = {"n": 0}
    monkeypatch.setattr(ycr.time, "sleep", _sleep_stub_raising_sigint_on(1, sleep_calls))

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        with contextlib.redirect_stdout(io.StringIO()) as out:
            assert ycr.run("https://www.youtube.com/@example_channel/live", out_dir, poll_interval=0.1, quiet=True) == 0
        assert created == ["oldVideo001", "newVideo001"]
        assert "Live stream changed: oldVideo001 -> newVideo001" in out.getvalue()
        old_ids = [json.loads(x)["id"] for x in (out_dir / "comments_oldVideo001.jsonl").read_text(encoding="utf-8").splitlines()]
        new_ids = [json.loads(x)["id"] for x in (out_dir / "comments_newVideo001.jsonl").read_text(encoding="utf-8").splitlines()]
        assert (old_ids, new_ids) == (["a"], ["b"])
        assert json.loads((out_dir / "latest_comment.json").read_text(encoding="utf-8"))["id"] == "b"
        assert json.loads((out_dir / "status.json").read_text(encoding="utf-8"))["video_id"] == "newVideo001"


def _live_chat_page(continuation: str) -> str:
    views = [{"continuation": {"reloadContinuationData": {"continuation": c}}} for c in ("top", continuation)]
    header = {"liveChatHeaderRenderer": {"viewSelector": {"sortFilterSubMenuRenderer": {"subMenuItems": views}}}}
    data = {"contents": {"liveChatRenderer": {"header": header}}}
    return f'<script nonce="x">window["ytInitialData"] = {json.dumps(data)};</script>'


def test_comments_posted_before_connecting_are_read(monkeypatch) -> None:
    """起動後・接続前のコメントは過去分から拾い、起動前のコメントは拾わない (2026-12-18 の不具合)。"""
    chat = _FakeChat(batches=[[_item("old", "before the reader started", 1234567890), _item("new", "hello")]])
    monkeypatch.setattr(ycr, "_get_html", lambda url, _ua: _live_chat_page("all-chat"))
    monkeypatch.setattr(ycr.pytchat, "create", lambda **kwargs: chat)
    monkeypatch.setattr(ycr.time, "sleep", _sleep_stub_raising_sigint_on(1, {"n": 0}))
    with tempfile.TemporaryDirectory() as tmp:
        assert ycr.run("abcdefghijk", Path(tmp), poll_interval=0.1, quiet=True) == 0
        lines = (Path(tmp) / "comments_abcdefghijk.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(line)["id"] for line in lines] == ["new"]
    assert chat.continuation == "all-chat"


def test_connects_without_past_comments_when_the_page_changed(monkeypatch) -> None:
    chat = _FakeChat(batches=[])
    monkeypatch.setattr(ycr, "_get_html", lambda url, _ua: "<html></html>")
    monkeypatch.setattr(ycr.pytchat, "create", lambda **kwargs: chat)
    with contextlib.redirect_stderr(io.StringIO()) as err:
        assert ycr._connect("abcdefghijk") is chat
    assert not hasattr(chat, "continuation") and "past comments are not available" in err.getvalue()


def test_live_page_is_confirmed_with_is_live_now(monkeypatch) -> None:
    """/live の canonical と "isLive":true は配信していない枠にも出る (2026-10-17) ので、watch ページの isLiveNow で確かめる。"""
    live_page = '<link rel="canonical" href="https://www.youtube.com/watch?v=endedVid002">"isLive":true'
    watch = {"now": '"liveBroadcastDetails":{"isLiveNow":false}'}
    pages = {"https://www.youtube.com/channel/UCexample/live": live_page}
    monkeypatch.setattr(ycr, "_get_html", lambda url: pages.get(url, watch["now"]))
    assert ycr._live_video_id_from_page("UCexample") is None
    watch["now"] = '"liveBroadcastDetails":{"isLiveNow":true,"startTimestamp":"2026-10-17T07:16:27+00:00"}'
    assert ycr._live_video_id_from_page("UCexample") == "endedVid002"
    pages["https://www.youtube.com/channel/UCexample/live"] = '<link rel="canonical" href="https://www.youtube.com/channel/UCexample">'
    assert ycr._live_video_id_from_page("UCexample") is None  # 配信前


def test_stale_search_result_is_not_used(monkeypatch) -> None:
    """search.list が終わった配信を返しても、isLiveNow でなければ使わず /live を待つ。"""
    monkeypatch.setattr(ycr, "_resolve_channel_id", lambda text: "UCexample")
    monkeypatch.setattr(ycr, "_find_live_video_id", lambda channel_id: "endedVid002")
    monkeypatch.setattr(ycr, "_is_live_now", lambda video_id: video_id == "liveVid0003")
    monkeypatch.setattr(ycr, "_live_video_id_from_page", lambda channel_id: "liveVid0003")
    monkeypatch.setattr(ycr, "LIVE_WAIT_SEC", 0)
    with contextlib.redirect_stdout(io.StringIO()):
        assert ycr.extract_video_id("https://www.youtube.com/@example_channel/live") == "liveVid0003"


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
        test_reconnect_on_swallowed_exception,
        test_gives_up_after_max_reconnects,
        test_waits_for_live_when_channel_not_live_yet,
        test_follows_the_channel_when_the_live_stream_changes,
        test_comments_posted_before_connecting_are_read,
        test_connects_without_past_comments_when_the_page_changed,
        test_live_page_is_confirmed_with_is_live_now,
        test_stale_search_result_is_not_used,
    ):
        mp = _FakeMonkeypatch()
        mp.setattr(ycr, "_get_html", _no_network)
        try:
            test_func(mp)
        finally:
            mp.undo()
    print("OK")


if __name__ == "__main__":
    _run_as_script()
    sys.exit(0)
