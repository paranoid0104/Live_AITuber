from __future__ import annotations

import argparse
import errno
import json
import os
import re
import signal
import sys
import time
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytchat


VIDEO_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{11}$")
CHANNEL_ID_RE = re.compile(r"^UC[a-zA-Z0-9_-]{22}$")
HANDLE_RE = re.compile(r"@([a-zA-Z0-9._-]+)")
YT_API_BASE = "https://www.googleapis.com/youtube/v3"

# pytchat (hold_exception=True既定) は fetch/parse 例外を握り込んで terminate()
# するだけなので、is_alive()==False を「配信終了」と誤判定しないよう自前で再接続する。
MAX_RECONNECTS = 12
RECONNECT_HEALTHY_SEC = 60.0
LIVE_WAIT_SEC = 30.0  # 配信開始待ちのポーリング間隔
# チャンネル URL で起動した時、/live の配信がこの間隔で別の動画に変わっていないか見る (配信の取り直しで video_id が変わる)
LIVE_RECHECK_SEC = 60.0
# live_chat ページは "Mozilla/5.0" だけだと ytInitialData の無い別の HTML を返す (2026-12-18 実測)
CHROME_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
             "Chrome/140.0.0.0 Safari/537.36")
# latest_comment.json に載せる直近コメントの数 (フロントの 1 秒ポーリングの間に来た分を拾う)
RECENT_COMMENTS = 20


def _reconnect_delay(n: int) -> float:
    """再接続の待ち時間 (指数バックオフ、上限60秒): 5, 10, 20, 40, 60, 60, ..."""
    return min(5 * 2 ** (n - 1), 60)


def _held_exception(chat: Any) -> Exception | None:
    """pytchat が内部に握り込んだ例外を raise_for_status() 経由で取り出す。無ければ None。"""
    try:
        chat.raise_for_status()
    except Exception as exc:
        return exc
    return None


@dataclass
class ChatComment:
    id: str
    message: str
    author_name: str
    author_channel_id: str
    author_image_url: str
    elapsed_time: str
    timestamp: int
    received_at: str
    amount: str | None = None
    currency: str | None = None
    type: str | None = None


def _load_dotenv() -> None:
    """Load KEY=VALUE pairs from a sibling .env into os.environ (stdlib only).

    Existing environment variables take precedence and are never overwritten.
    Tolerates spaces around '=', surrounding quotes, blank lines, and # comments.
    """
    env_path = Path(__file__).resolve().parent / ".env"
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip().strip('"').strip("'")
        os.environ[key] = value


def _yt_api_get(path: str, params: dict[str, Any]) -> dict[str, Any]:
    _load_dotenv()
    api_key = os.environ.get("YOUTUBE_API_KEY")
    if not api_key:
        raise ValueError(
            "YOUTUBE_API_KEY is not set. Set it to resolve the live video_id "
            "via the YouTube Data API v3."
        )
    query = dict(params)
    query["key"] = api_key
    url = f"{YT_API_BASE}/{path}?{urllib.parse.urlencode(query)}"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve_channel_id(text: str) -> str | None:
    match = re.search(r"channel/(UC[a-zA-Z0-9_-]{22})", text)
    if match:
        return match.group(1)
    if CHANNEL_ID_RE.match(text.strip()):
        return text.strip()
    match = HANDLE_RE.search(text)
    if match:
        data = _yt_api_get("channels", {"part": "id", "forHandle": match.group(1)})
        items = data.get("items") or []
        if items:
            return items[0].get("id")
    return None


def _find_live_video_id(channel_id: str) -> str | None:
    data = _yt_api_get("search", {
        "part": "id",
        "channelId": channel_id,
        "eventType": "live",
        "type": "video",
        "maxResults": 1,
    })
    for item in data.get("items") or []:
        vid = item.get("id", {}).get("videoId")
        if isinstance(vid, str) and VIDEO_ID_RE.match(vid):
            return vid
    return None


def _direct_video_id(text: str) -> str | None:
    """video_id そのものか動画 URL なら video_id。チャンネル URL などは None。"""
    if VIDEO_ID_RE.match(text):
        return text

    patterns = [
        r"[?&]v=([a-zA-Z0-9_-]{11})",
        r"youtu\.be/([a-zA-Z0-9_-]{11})",
        r"youtube\.com/live/([a-zA-Z0-9_-]{11})",
        r"youtube\.com/shorts/([a-zA-Z0-9_-]{11})",
        r"youtube\.com/embed/([a-zA-Z0-9_-]{11})",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    return None


def extract_video_id(value: str) -> str:
    text = value.strip()
    video_id = _direct_video_id(text)
    if video_id:
        return video_id

    channel_id = _resolve_channel_id(text)
    if channel_id:
        video_id = _find_live_video_id(channel_id)
        if video_id and _is_live_now(video_id):  # search.list は終わった配信を返し続けることがある
            return video_id
        return _wait_for_live(channel_id)

    raise ValueError("YouTube video_id or URL could not be parsed.")


def _get_html(url: str, user_agent: str = "Mozilla/5.0") -> str:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent, "Accept-Language": "ja"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode("utf-8", "replace")


def _is_live_now(video_id: str) -> bool:
    """watch ページの liveBroadcastDetails.isLiveNow で、その動画がいま配信中か。

    /live ページの "isLive":true は配信していない待機中の枠や終わった直後の配信にも付く (2026-10-17 実測:
    終了済みの動画 が /live の canonical に出て isLive:true、watch ページは isLiveNow:false)。
    """
    return '"isLiveNow":true' in _get_html(f"https://www.youtube.com/watch?v={video_id}")


def _live_video_id_from_page(channel_id: str) -> str | None:
    """チャンネルの /live ページから配信中の video_id を拾う。Data API のクォータを使わない。

    配信中は canonical が watch?v=<id> で "isLive":true、配信前はチャンネル URL になる (2026-09-27 実測)。
    ただし配信していない枠でも canonical と "isLive":true が出ることがあるので、watch ページの isLiveNow で確かめる。
    "isLiveNow" は /channel/<id>/live 形式だと載らないので、別に watch ページを取る。
    """
    html = _get_html(f"https://www.youtube.com/channel/{channel_id}/live")
    if '"isLive":true' not in html:
        return None
    match = re.search(r'<link rel="canonical" href="https://www\.youtube\.com/watch\?v=([a-zA-Z0-9_-]{11})"', html)
    return match.group(1) if match and _is_live_now(match.group(1)) else None


def _wait_for_live(channel_id: str) -> str:
    """キャラを先に起動して後から配信を始める運用向けに、配信開始まで待つ。

    search.list は 1 回 100 quota (日 100 回) なので待機中のポーリングには使わず、/live ページを見る。
    """
    # ponytail: YouTube が /live の HTML を変えると永遠に待つ。その時は数分おきに _find_live_video_id を混ぜる
    print(f"No live stream yet on {channel_id}; waiting (checking every {LIVE_WAIT_SEC:.0f}s)...", flush=True)
    while True:
        time.sleep(LIVE_WAIT_SEC)
        try:
            video_id = _live_video_id_from_page(channel_id)
        except Exception as exc:  # ネットワーク瞬断等では諦めない
            print(f"Warning: live check failed (retrying): {exc}", file=sys.stderr, flush=True)
            continue
        if video_id:
            print(f"Live stream started: {video_id}", flush=True)
            return video_id


def _live_now(channel_id: str) -> str | None:
    """チャンネルの今の配信の video_id (配信していない・確認に失敗した時は None)。"""
    try:
        return _live_video_id_from_page(channel_id)
    except Exception as exc:  # ネットワーク瞬断等。今の接続はそのまま続ける
        print(f"Warning: live check failed: {exc}", file=sys.stderr, flush=True)
        return None


def _history_continuation(video_id: str) -> str:
    """チャットページの「すべてのチャット」の continuation。最初の応答に直近の過去コメント (約 70 件) も入る。"""
    html = _get_html(f"https://www.youtube.com/live_chat?is_popout=1&v={video_id}", CHROME_UA)
    match = re.search(r'window\["ytInitialData"\]\s*=\s*(\{.*?\});</script>', html)
    if not match:
        raise ValueError("ytInitialData not found in the live_chat page")
    header = json.loads(match.group(1))["contents"]["liveChatRenderer"]["header"]["liveChatHeaderRenderer"]
    views = header["viewSelector"]["sortFilterSubMenuRenderer"]["subMenuItems"]  # [トップのチャット, すべてのチャット]
    return views[-1]["continuation"]["reloadContinuationData"]["continuation"]


def _connect(video_id: str) -> Any:
    """pytchat で接続する。接続より前に届いたコメントも取れるよう、過去分つきの continuation から始める。

    pytchat の既定は接続後のコメントだけを返す (past_sec を増やしても YouTube が過去分を返さない。2026-12-18 実測)。
    配信開始に気付くまで最大 30 秒ほどかかるので、その間のコメントを全部落としていた。
    """
    chat = pytchat.create(video_id=video_id, interruptable=False)  # SIGINT は reader 側の stop() で扱う
    try:
        chat.continuation = _history_continuation(video_id)
    except Exception as exc:  # ページの形が変わっても、接続後のコメントは今まで通り読む
        print(f"Warning: past comments are not available (new ones still are): {exc!r}", file=sys.stderr, flush=True)
    return chat


def comment_from_item(item: Any) -> ChatComment:
    author = getattr(item, "author", None)
    amount = getattr(item, "amountString", None) or getattr(item, "amountValue", None)
    currency = getattr(item, "currency", None)
    comment_type = getattr(item, "type", None)
    return ChatComment(
        id=str(getattr(item, "id", "")),
        message=str(getattr(item, "message", "")),
        author_name=str(getattr(author, "name", "")),
        author_channel_id=str(getattr(author, "channelId", "")),
        author_image_url=str(getattr(author, "imageUrl", "") or ""),
        elapsed_time=str(getattr(item, "elapsedTime", "")),
        timestamp=int(getattr(item, "timestamp", 0) or 0),
        received_at=datetime.now(timezone.utc).isoformat(),
        amount=str(amount) if amount not in (None, "") else None,
        currency=str(currency) if currency not in (None, "") else None,
        type=str(comment_type) if comment_type not in (None, "") else None,
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    # Windows では git diff 等が status.json を一瞬 mmap することがあり、
    # その間に write_text (truncate) すると errno.EINVAL
    # (Win32 ERROR_USER_MAPPED_FILE) で失敗する。少し待って再試行する。
    attempts = 5
    for attempt in range(attempts):
        try:
            path.write_text(text, encoding="utf-8")
            return
        except OSError as exc:
            if exc.errno == errno.EINVAL and attempt < attempts - 1:
                time.sleep(0.05 * (attempt + 1))
                continue
            raise


def latest_payload(recent: deque[dict[str, Any]]) -> dict[str, Any]:
    """latest_comment.json: the newest comment's fields plus the last few comments.

    The frontend polls once a second; "recent" lets it pick up every comment that
    arrived in between instead of only the newest one.
    """
    return {**recent[-1], "recent": list(recent)}


def write_status(path: Path, payload: dict[str, Any]) -> None:
    # status.json はあくまで参考情報なので、書き込みに失敗しても本体の
    # チャット読み取りループを落とさない。
    try:
        write_json(path, payload)
    except OSError as exc:
        print(f"Warning: status write failed (continuing): {exc}", file=sys.stderr, flush=True)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def run(video_or_url: str, output_dir: Path, poll_interval: float, quiet: bool) -> int:
    started_ms = time.time() * 1000  # これより前に投稿されたコメントは過去分として読み飛ばす
    video_id = extract_video_id(video_or_url)
    # チャンネル URL で起動した時だけ、配信の取り直し (OBS の再起動など) で video_id が変わったら乗り換える。
    # 2026-10-17: 前の配信が YouTube 上でまだ配信中扱いの間に起動して古い video_id を掴み、16:16 に始まった
    # 新しい配信のコメントを 1 件も取れなかった (古い方は終わっても pytchat の is_alive が True のままだった)
    channel_id = None if _direct_video_id(video_or_url.strip()) else _resolve_channel_id(video_or_url.strip())
    last_live_check = time.monotonic()
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_path = output_dir / "latest_comment.json"
    log_path = output_dir / f"comments_{video_id}.jsonl"
    status_path = output_dir / "status.json"
    running = True

    def stop(_signum: int, _frame: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    write_status(status_path, {
        "ok": True,
        "state": "starting",
        "video_id": video_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "latest_comment_path": str(latest_path),
        "log_path": str(log_path),
    })

    if not quiet:
        print(f"Connecting to YouTube live chat: {video_id}", flush=True)

    chat = _connect(video_id)
    seen_ids: set[str] = set()
    recent: deque[dict[str, Any]] = deque(maxlen=RECENT_COMMENTS)
    reconnects = 0
    connected_at = time.monotonic()
    create_error: Exception | None = None

    try:
        while running:
            if chat is not None:
                # sync_items() は使わない: 最初のコメントの古さだけ以後の全コメントを遅らせて渡すので、
                # 過去分から読み始めると新着が何分も遅れる
                for item in chat.get().items:
                    comment = comment_from_item(item)
                    if comment.id and comment.id in seen_ids:
                        continue
                    if 0 < comment.timestamp < started_ms:
                        continue
                    if comment.id:
                        seen_ids.add(comment.id)
                    payload = asdict(comment)
                    append_jsonl(log_path, payload)
                    recent.append(payload)
                    write_json(latest_path, latest_payload(recent))
                    if not quiet:
                        print(f"[{comment.elapsed_time}] {comment.author_name}: {comment.message}", flush=True)

            healthy = chat is not None and chat.is_alive() and not chat.is_replay()
            if healthy:
                if reconnects and time.monotonic() - connected_at >= RECONNECT_HEALTHY_SEC:
                    reconnects = 0  # 60秒安定したら再接続カウンタをリセット
                write_status(status_path, {
                    "ok": True,
                    "state": "running" if running else "stopping",
                    "video_id": video_id,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "seen_count": len(seen_ids),
                    "latest_comment_path": str(latest_path),
                    "log_path": str(log_path),
                })
                if channel_id and time.monotonic() - last_live_check >= LIVE_RECHECK_SEC:
                    last_live_check = time.monotonic()
                    live_id = _live_now(channel_id)
                    if live_id and live_id != video_id:
                        print(f"Live stream changed: {video_id} -> {live_id}; following the channel", flush=True)
                        try:
                            chat.terminate()
                        except Exception:
                            pass
                        video_id = live_id
                        log_path = output_dir / f"comments_{video_id}.jsonl"
                        reconnects = 0
                        try:
                            chat = _connect(video_id)
                            connected_at = time.monotonic()
                        except Exception as exc:  # 次の周回の再接続 (新しい video_id) に任せる
                            chat = None
                            create_error = exc
                        continue
                time.sleep(max(0.1, poll_interval))
                continue

            # pytchat が止まった (例外は内部で握りつぶされている) → 再接続。
            # state は "running" のまま維持する: conductor は running→stopped の遷移で
            # クロージング処理を発火するため、再接続を配信終了として扱ってはいけない。
            if chat is not None:
                reason = _held_exception(chat) or (
                    "replay mode (live chat unavailable)" if chat.is_replay() else "is_alive=False"
                )
                try:
                    chat.terminate()
                except Exception:
                    pass
                chat = None
            else:
                reason = create_error

            reconnects += 1
            if reconnects > MAX_RECONNECTS:
                print(
                    f"Error: chat source stopped and {MAX_RECONNECTS} reconnects failed; giving up ({reason!r})",
                    file=sys.stderr,
                    flush=True,
                )
                break

            delay = _reconnect_delay(reconnects)
            print(
                f"Warning: chat source stopped ({reason!r}); reconnect #{reconnects}/{MAX_RECONNECTS} in {delay:.0f}s",
                file=sys.stderr,
                flush=True,
            )
            write_status(status_path, {
                "ok": True,
                "state": "running",
                "video_id": video_id,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "seen_count": len(seen_ids),
                "reconnecting": reconnects,
                "last_error": repr(reason),
                "latest_comment_path": str(latest_path),
                "log_path": str(log_path),
            })
            time.sleep(delay)

            if channel_id:  # 前の配信が終わって切れたのなら、チャンネルの今の配信に繋ぎ直す
                live_id = _live_now(channel_id)
                if live_id and live_id != video_id:
                    print(f"Live stream changed: {video_id} -> {live_id}; following the channel", flush=True)
                    video_id = live_id
                    log_path = output_dir / f"comments_{video_id}.jsonl"
            try:
                chat = _connect(video_id)
                connected_at = time.monotonic()
                create_error = None
            except Exception as exc:
                chat = None
                create_error = exc
    except Exception as exc:
        write_status(status_path, {
            "ok": False,
            "state": "error",
            "video_id": video_id,
            "error": str(exc),
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        raise
    finally:
        if chat is not None:
            try:
                chat.terminate()
            except Exception:
                pass

    write_status(status_path, {
        "ok": True,
        "state": "stopped",
        "video_id": video_id,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "seen_count": len(seen_ids),
        "latest_comment_path": str(latest_path),
        "log_path": str(log_path),
    })
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Read YouTube Live chat comments with pytchat.")
    parser.add_argument("video", help="YouTube video_id or live URL")
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "output"),
                        help="Directory for latest_comment.json and JSONL logs (default: output/ next to this script)")
    parser.add_argument("--poll-interval", type=float, default=2.0, help="Polling interval seconds")
    parser.add_argument("--quiet", action="store_true", help="Do not print comments to stdout")
    args = parser.parse_args()

    try:
        return run(args.video, Path(args.output_dir), args.poll_interval, args.quiet)
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
