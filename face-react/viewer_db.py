"""
viewer_db.py - 視聴者管理データベース (SQLite)

配信視聴者ごとの情報を管理する。LLM を通さない決定論的処理。

管理する情報:
  - ユーザー識別 (platform + user_id)
  - 呼び名 (display_name): /name コマンドで登録
  - レベル / 経験値 (level / exp): コメントを拾うたびに加算
  - 好感度 (affinity): レベルに応じて変化

機密情報の段階開放:
  - secrets テーブルに「キーワード・必要レベル・解禁文」を登録
  - 視聴者のレベルが必要レベル以上なら解禁文を、未満なら None を返す
  - 判定は完全に決定論的 (LLM を通さない)

設計方針:
  - ファイル1個 (viewers.db) で完結。標準ライブラリ sqlite3 のみ使用。
  - 同時コメントに耐えるよう、書き込みは短いトランザクションで完結。
  - platform + user_id を複合主キーにし、YouTube/Twitch の ID 衝突を防ぐ。
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Optional

# DB ファイルの場所 (Face-react ディレクトリ内)
DB_PATH = Path(__file__).parent / "viewers.db"

# レベルアップに必要な経験値の計算。
# level N → N+1 に必要な exp = BASE + N * STEP  (緩やかな上昇)
EXP_BASE = 5
EXP_STEP = 3

# 1コメント拾うごとに得られる経験値
EXP_PER_COMMENT = 1

# スレッドセーフ用ロック (sqlite3 自体も直列化するが念のため)
_lock = threading.Lock()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), timeout=10.0)
    conn.row_factory = sqlite3.Row
    # WAL モード: 読み書きの同時実行に強い (配信向き)
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db():
    """テーブルを作成 (既にあれば何もしない)。起動時に1回呼ぶ。"""
    with _lock, _connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS viewers (
                platform     TEXT NOT NULL,
                user_id      TEXT NOT NULL,
                display_name TEXT,
                level        INTEGER NOT NULL DEFAULT 1,
                exp          INTEGER NOT NULL DEFAULT 0,
                affinity     INTEGER NOT NULL DEFAULT 0,
                comment_count INTEGER NOT NULL DEFAULT 0,
                first_seen   REAL NOT NULL,
                last_seen    REAL NOT NULL,
                PRIMARY KEY (platform, user_id)
            );
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS secrets (
                keyword        TEXT PRIMARY KEY,
                required_level INTEGER NOT NULL,
                reveal_text    TEXT NOT NULL,
                locked_text    TEXT NOT NULL DEFAULT 'それは禁則事項です'
            );
        """)
        # migration: name_registered カラム (/name コマンドで明示登録したか)。
        # display_name は初コメント時に author_name が自動で入るため、
        # 「/name で登録したか」はこのフラグでしか判別できない。
        cols = [r[1] for r in conn.execute("PRAGMA table_info(viewers)")]
        if "name_registered" not in cols:
            conn.execute(
                "ALTER TABLE viewers ADD COLUMN name_registered INTEGER NOT NULL DEFAULT 0"
            )
        conn.commit()


def exp_to_next(level: int) -> int:
    """level → level+1 に必要な総経験値"""
    return EXP_BASE + level * EXP_STEP


def _level_from_total_exp(total_exp: int) -> tuple[int, int]:
    """累計 exp から (level, 現レベル内の余り exp) を計算"""
    level = 1
    remaining = total_exp
    while remaining >= exp_to_next(level):
        remaining -= exp_to_next(level)
        level += 1
        if level > 999:  # 暴走防止
            break
    return level, remaining


def get_viewer(platform: str, user_id: str) -> Optional[dict]:
    """視聴者情報を取得。いなければ None。"""
    with _lock, _connect() as conn:
        row = conn.execute(
            "SELECT * FROM viewers WHERE platform=? AND user_id=?",
            (platform, user_id),
        ).fetchone()
        return dict(row) if row else None


def ensure_viewer(platform: str, user_id: str,
                  default_name: Optional[str] = None) -> dict:
    """視聴者がいなければ新規作成し、情報を返す。"""
    now = time.time()
    with _lock, _connect() as conn:
        row = conn.execute(
            "SELECT * FROM viewers WHERE platform=? AND user_id=?",
            (platform, user_id),
        ).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO viewers (platform, user_id, display_name, "
                "level, exp, affinity, comment_count, first_seen, last_seen) "
                "VALUES (?, ?, ?, 1, 0, 0, 0, ?, ?)",
                (platform, user_id, default_name, now, now),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM viewers WHERE platform=? AND user_id=?",
                (platform, user_id),
            ).fetchone()
        return dict(row)


def set_display_name(platform: str, user_id: str, name: str) -> dict:
    """/name コマンド: 呼び名を登録。視聴者がいなければ作成。"""
    name = name.strip()[:32]  # 長すぎる名前は切る
    ensure_viewer(platform, user_id, default_name=name)
    now = time.time()
    with _lock, _connect() as conn:
        conn.execute(
            "UPDATE viewers SET display_name=?, name_registered=1, last_seen=? "
            "WHERE platform=? AND user_id=?",
            (name, now, platform, user_id),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM viewers WHERE platform=? AND user_id=?",
            (platform, user_id),
        ).fetchone()
        return dict(row)


def list_viewers() -> list[dict]:
    """全視聴者を last_seen 降順で返す (設定画面の視聴者情報ブラウザ用)。"""
    with _lock, _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM viewers ORDER BY last_seen DESC"
        ).fetchall()
        return [dict(row) for row in rows]


def update_viewer(platform: str, user_id: str,
                  display_name: Optional[str] = None,
                  name_registered: Optional[bool] = None) -> Optional[dict]:
    """視聴者の編集可能フィールドだけを更新する (設定画面用)。

    渡されたフィールドのみ UPDATE する。level/exp 等の実績値はここでは触らない。
    該当行が無ければ None を返す (新規作成はしない)。
    """
    sets: list[str] = []
    params: list = []
    if display_name is not None:
        sets.append("display_name=?")
        params.append(display_name.strip()[:32])
    if name_registered is not None:
        sets.append("name_registered=?")
        params.append(1 if name_registered else 0)
    with _lock, _connect() as conn:
        row = conn.execute(
            "SELECT * FROM viewers WHERE platform=? AND user_id=?",
            (platform, user_id),
        ).fetchone()
        if row is None:
            return None
        if sets:
            sets.append("last_seen=?")
            params.append(time.time())
            conn.execute(
                f"UPDATE viewers SET {', '.join(sets)} WHERE platform=? AND user_id=?",
                (*params, platform, user_id),
            )
            conn.commit()
        row = conn.execute(
            "SELECT * FROM viewers WHERE platform=? AND user_id=?",
            (platform, user_id),
        ).fetchone()
        return dict(row)


def delete_viewer(platform: str, user_id: str) -> bool:
    """視聴者行を削除する (テストデータ掃除用)。削除できたら True。"""
    with _lock, _connect() as conn:
        cur = conn.execute(
            "DELETE FROM viewers WHERE platform=? AND user_id=?",
            (platform, user_id),
        )
        conn.commit()
        return cur.rowcount > 0


def add_comment_exp(platform: str, user_id: str,
                    default_name: Optional[str] = None,
                    exp_gain: int = EXP_PER_COMMENT) -> dict:
    """
    コメントを拾ったときに呼ぶ。経験値を加算し、レベルを再計算する。
    返り値に leveled_up (bool) と old_level / new_level を含む。
    """
    now = time.time()
    with _lock, _connect() as conn:
        row = conn.execute(
            "SELECT * FROM viewers WHERE platform=? AND user_id=?",
            (platform, user_id),
        ).fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO viewers (platform, user_id, display_name, "
                "level, exp, affinity, comment_count, first_seen, last_seen) "
                "VALUES (?, ?, ?, 1, 0, 0, 0, ?, ?)",
                (platform, user_id, default_name, now, now),
            )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM viewers WHERE platform=? AND user_id=?",
                (platform, user_id),
            ).fetchone()

        old_level = row["level"]
        # 累計 exp を求めるため、これまでのレベル分の exp を足し戻す
        total_exp = row["exp"]
        for lv in range(1, old_level):
            total_exp += exp_to_next(lv)
        total_exp += exp_gain

        new_level, remainder = _level_from_total_exp(total_exp)
        # 好感度はレベルに連動 (レベル×10 を基本値に)
        new_affinity = new_level * 10

        conn.execute(
            "UPDATE viewers SET level=?, exp=?, affinity=?, "
            "comment_count=comment_count+1, last_seen=? "
            "WHERE platform=? AND user_id=?",
            (new_level, remainder, new_affinity, now, platform, user_id),
        )
        conn.commit()
        updated = dict(conn.execute(
            "SELECT * FROM viewers WHERE platform=? AND user_id=?",
            (platform, user_id),
        ).fetchone())

    updated["leveled_up"] = new_level > old_level
    updated["old_level"] = old_level
    updated["new_level"] = new_level
    return updated


# =============================================================
# 機密情報の段階開放
# =============================================================

def register_secret(keyword: str, required_level: int, reveal_text: str,
                    locked_text: str = "それは禁則事項です"):
    """機密情報を登録 (管理用)。"""
    with _lock, _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO secrets "
            "(keyword, required_level, reveal_text, locked_text) "
            "VALUES (?, ?, ?, ?)",
            (keyword, required_level, reveal_text, locked_text),
        )
        conn.commit()


def check_secret(text: str, viewer_level: int) -> Optional[dict]:
    """
    入力テキストに機密キーワードが含まれるか判定。
    含まれる場合、視聴者レベルに応じて結果を返す。含まれなければ None。

    返り値 (dict):
      keyword:    マッチしたキーワード
      unlocked:   レベルが足りて解禁されたか (bool)
      text:       キャラクターが喋るべき固定文 (解禁文 or ロック文)
      required_level: 必要レベル

    複数マッチした場合は、最初に見つかったものを返す。
    """
    with _lock, _connect() as conn:
        rows = conn.execute("SELECT * FROM secrets").fetchall()
    for row in rows:
        if row["keyword"] in text:
            unlocked = viewer_level >= row["required_level"]
            return {
                "keyword": row["keyword"],
                "unlocked": unlocked,
                "text": row["reveal_text"] if unlocked else row["locked_text"],
                "required_level": row["required_level"],
            }
    return None


# =============================================================
# スタンドアロン: 初期化 + サンプル機密登録 + 動作テスト
# =============================================================
if __name__ == "__main__":
    init_db()
    print(f"DB initialized: {DB_PATH}")

    # サンプル機密: 「サンプル」を Lv10 で解禁
    register_secret("サンプル", 10, "これはサンプルの解禁文です")
    print("Registered secret: サンプル (required level 10)")

    # 動作テスト
    print("\n=== テスト ===")
    v = ensure_viewer("youtube", "testuser001", "テスト視聴者")
    print(f"新規視聴者: Lv{v['level']} exp={v['exp']} 名前={v['display_name']}")

    # /name でリネーム
    v = set_display_name("youtube", "testuser001", "テスト名")
    print(f"リネーム後: 名前={v['display_name']}")

    # コメントを15回拾ってレベルアップを観察
    for i in range(15):
        r = add_comment_exp("youtube", "testuser001")
        flag = " ★LEVEL UP★" if r["leveled_up"] else ""
        print(f"  コメント{i+1}: Lv{r['level']} exp={r['exp']} 好感度={r['affinity']}{flag}")

    # 機密チェック (レベル不足)
    lv = get_viewer("youtube", "testuser001")["level"]
    print(f"\n現在 Lv{lv}")
    res = check_secret("サンプルって何?", lv)
    print(f"  'サンプル' 質問 → unlocked={res['unlocked']}: 「{res['text']}」")

    # レベルを10まで上げて再チェック
    for _ in range(200):
        r = add_comment_exp("youtube", "testuser001")
        if r["level"] >= 10:
            break
    lv = get_viewer("youtube", "testuser001")["level"]
    res = check_secret("サンプルって何?", lv)
    print(f"  Lv{lv}で再質問 → unlocked={res['unlocked']}: 「{res['text']}」")
