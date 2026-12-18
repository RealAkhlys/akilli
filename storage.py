import json
import os
import re
import sqlite3
from contextlib import contextmanager

DB_FILENAME = "activity.db"
LEGACY_JSON_FILENAME = "activity_log.json"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS steps (
    step_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    trigger TEXT NOT NULL,
    action TEXT,
    captured_text_input TEXT,
    window_title TEXT,
    image_path TEXT,
    caption TEXT,
    ocr_text TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS steps_fts USING fts5(
    window_title,
    ocr_text,
    caption,
    action,
    captured_text_input,
    content='steps',
    content_rowid='step_id'
);

CREATE TRIGGER IF NOT EXISTS steps_ai AFTER INSERT ON steps BEGIN
    INSERT INTO steps_fts(rowid, window_title, ocr_text, caption, action, captured_text_input)
    VALUES (new.step_id, new.window_title, new.ocr_text, new.caption, new.action, new.captured_text_input);
END;

CREATE TRIGGER IF NOT EXISTS steps_ad AFTER DELETE ON steps BEGIN
    INSERT INTO steps_fts(steps_fts, rowid, window_title, ocr_text, caption, action, captured_text_input)
    VALUES ('delete', old.step_id, old.window_title, old.ocr_text, old.caption, old.action, old.captured_text_input);
END;

CREATE TRIGGER IF NOT EXISTS steps_au AFTER UPDATE ON steps BEGIN
    INSERT INTO steps_fts(steps_fts, rowid, window_title, ocr_text, caption, action, captured_text_input)
    VALUES ('delete', old.step_id, old.window_title, old.ocr_text, old.caption, old.action, old.captured_text_input);
    INSERT INTO steps_fts(rowid, window_title, ocr_text, caption, action, captured_text_input)
    VALUES (new.step_id, new.window_title, new.ocr_text, new.caption, new.action, new.captured_text_input);
END;
"""


def get_db_path(session_dir: str) -> str:
    return os.path.join(session_dir, DB_FILENAME)


@contextmanager
def _connect(session_dir: str):
    db_path = get_db_path(session_dir)
    conn = sqlite3.connect(db_path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(session_dir: str) -> str:
    """Initializes SQLite WAL database and FTS5 index for a session."""
    os.makedirs(session_dir, exist_ok=True)
    with _connect(session_dir) as conn:
        conn.executescript(_SCHEMA_SQL)
    return get_db_path(session_dir)


def get_last_step_id(session_dir: str) -> int:
    """Returns the highest step_id recorded in the session, or 0."""
    db_path = get_db_path(session_dir)
    if os.path.exists(db_path):
        with _connect(session_dir) as conn:
            row = conn.execute("SELECT COALESCE(MAX(step_id), 0) AS max_id FROM steps").fetchone()
            return int(row["max_id"]) if row else 0

    legacy_path = os.path.join(session_dir, LEGACY_JSON_FILENAME)
    if os.path.exists(legacy_path):
        try:
            with open(legacy_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return int(data[-1]["step_id"]) if data else 0
        except Exception:
            return 0
    return 0


def insert_step(session_dir: str, entry: dict) -> int:
    """Inserts a single step in O(1) and returns its assigned step_id."""
    init_db(session_dir)
    with _connect(session_dir) as conn:
        cur = conn.execute(
            """
            INSERT INTO steps (
                step_id, timestamp, trigger, action, captured_text_input,
                window_title, image_path, caption, ocr_text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entry.get("step_id"),
                entry["timestamp"],
                entry["trigger"],
                entry.get("action"),
                entry.get("captured_text_input"),
                entry.get("window_title"),
                entry.get("image_path"),
                entry.get("caption"),
                entry.get("ocr_text"),
            ),
        )
        return int(cur.lastrowid)


def update_step_annotations(
    session_dir: str,
    step_id: int,
    caption: str | None = None,
    ocr_text: str | None = None,
) -> None:
    """Updates caption and/or ocr_text for an existing step."""
    db_path = get_db_path(session_dir)
    if not os.path.exists(db_path):
        return
    with _connect(session_dir) as conn:
        if caption is not None and ocr_text is not None:
            conn.execute(
                "UPDATE steps SET caption = ?, ocr_text = ? WHERE step_id = ?",
                (caption, ocr_text, step_id),
            )
        elif caption is not None:
            conn.execute("UPDATE steps SET caption = ? WHERE step_id = ?", (caption, step_id))
        elif ocr_text is not None:
            conn.execute("UPDATE steps SET ocr_text = ? WHERE step_id = ?", (ocr_text, step_id))


def prune_old_images(session_dir: str, keep_last: int = 100) -> int:
    """Deletes image files beyond the newest `keep_last` steps while keeping OCR/timeline rows."""
    if keep_last <= 0:
        return 0
    db_path = get_db_path(session_dir)
    if not os.path.exists(db_path):
        return 0

    removed = 0
    with _connect(session_dir) as conn:
        rows = conn.execute(
            """
            SELECT step_id, image_path FROM steps
            WHERE image_path IS NOT NULL
            ORDER BY step_id DESC
            LIMIT -1 OFFSET ?
            """,
            (keep_last,),
        ).fetchall()
        for row in rows:
            abs_path = os.path.join(session_dir, row["image_path"])
            if os.path.exists(abs_path):
                try:
                    os.remove(abs_path)
                    removed += 1
                except OSError:
                    pass
            conn.execute("UPDATE steps SET image_path = NULL WHERE step_id = ?", (row["step_id"],))
    return removed


def load_steps(session_dir: str, limit: int | None = None) -> list[dict]:
    """Loads session steps (newest `limit` if given, in chronological order)."""
    db_path = get_db_path(session_dir)
    if os.path.exists(db_path):
        with _connect(session_dir) as conn:
            if limit is not None:
                rows = conn.execute(
                    "SELECT * FROM (SELECT * FROM steps ORDER BY step_id DESC LIMIT ?) ORDER BY step_id ASC",
                    (limit,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM steps ORDER BY step_id ASC").fetchall()
            return [dict(r) for r in rows]

    legacy_path = os.path.join(session_dir, LEGACY_JSON_FILENAME)
    if os.path.exists(legacy_path):
        with open(legacy_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data[-limit:] if limit is not None else data
    return []


def search_steps_fts(session_dir: str, keywords: set[str], limit: int = 10) -> list[dict]:
    """Searches steps using SQLite FTS5 BM25 ranking; returns matching step dicts."""
    db_path = get_db_path(session_dir)
    if not keywords or not os.path.exists(db_path):
        return []

    safe_tokens = [re.sub(r"[^\w]", "", kw) for kw in keywords]
    safe_tokens = [t for t in safe_tokens if len(t) >= 2]
    if not safe_tokens:
        return []

    fts_query = " OR ".join(f'"{t}"*' for t in safe_tokens)
    with _connect(session_dir) as conn:
        try:
            rows = conn.execute(
                """
                SELECT s.*, bm25(steps_fts, 5.0, 2.0, 1.5, 1.0, 1.5) AS rank
                FROM steps_fts
                JOIN steps s ON s.step_id = steps_fts.rowid
                WHERE steps_fts MATCH ? AND s.image_path IS NOT NULL
                ORDER BY rank ASC, s.step_id DESC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
            return [dict(r) for r in rows]
        except sqlite3.OperationalError:
            return []
