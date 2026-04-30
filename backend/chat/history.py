"""
history.py — SQLite-backed conversation persistence.

Uses aiosqlite for fully async I/O.  The DB file lives at data/conversations.db
relative to the project root, and is created automatically on first use.

Schema
------
conversations(id TEXT PK, title TEXT, created_at TEXT, updated_at TEXT)
messages(id TEXT PK, conversation_id TEXT, role TEXT, content TEXT,
         thinking TEXT, sources_json TEXT, token_count INTEGER, created_at TEXT)
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

# ---------------------------------------------------------------------------
# DB path — project_root/data/conversations.db
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DB_PATH = _PROJECT_ROOT / "data" / "conversations.db"


# ---------------------------------------------------------------------------
# Schema DDL
# ---------------------------------------------------------------------------
_DDL = """
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    title       TEXT,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id                TEXT PRIMARY KEY,
    conversation_id   TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role              TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content           TEXT NOT NULL,
    thinking          TEXT,
    sources_json      TEXT,
    token_count       INTEGER DEFAULT 0,
    created_at        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_conv
    ON messages(conversation_id, created_at);
"""


async def init_db() -> None:
    """Create the DB file, directories, and tables if they don't exist yet."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(DB_PATH) as db:
        await db.executescript(_DDL)
        await db.commit()


# ---------------------------------------------------------------------------
# Conversation helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_title(first_message: str, max_chars: int = 60) -> str:
    """Derive a conversation title from the first user message."""
    title = first_message.strip().replace("\n", " ")
    if len(title) > max_chars:
        title = title[: max_chars - 3] + "..."
    return title


async def create_conversation(
    first_user_message: str,
    conversation_id: str | None = None,
) -> str:
    """
    Insert a new conversation row.  Returns the conversation UUID.
    If conversation_id is provided (e.g. client supplied one) it is used as-is.
    """
    cid = conversation_id or str(uuid.uuid4())
    title = _make_title(first_user_message)
    now = _now_iso()
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "INSERT INTO conversations(id, title, created_at, updated_at) VALUES (?,?,?,?)",
            (cid, title, now, now),
        )
        await db.commit()
    return cid


async def get_conversation(conversation_id: str) -> dict[str, Any] | None:
    """Return conversation row as dict, or None if not found."""
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
        ) as cur:
            row = await cur.fetchone()
    if row is None:
        return None
    return dict(row)


async def touch_conversation(conversation_id: str) -> None:
    """Update the updated_at timestamp of the given conversation."""
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (_now_iso(), conversation_id),
        )
        await db.commit()


async def list_conversations(limit: int = 20) -> list[dict[str, Any]]:
    """
    Return the most recent conversations with a message count.
    Ordered by updated_at DESC.
    """
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            """
            SELECT c.id, c.title, c.created_at, c.updated_at,
                   COUNT(m.id) AS message_count
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.id
            GROUP BY c.id
            ORDER BY c.updated_at DESC
            LIMIT ?
            """,
            (limit,),
        ) as cur:
            rows = await cur.fetchall()
    return [dict(r) for r in rows]


async def delete_conversation(conversation_id: str) -> bool:
    """Delete a conversation and all its messages (cascade). Returns True if row existed."""
    async with aiosqlite.connect(DB_PATH) as db:
        cur = await db.execute(
            "DELETE FROM conversations WHERE id = ?", (conversation_id,)
        )
        await db.commit()
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Message helpers
# ---------------------------------------------------------------------------

async def save_message(
    conversation_id: str,
    role: str,
    content: str,
    thinking: str | None = None,
    sources: list[dict] | None = None,
    token_count: int = 0,
) -> str:
    """Insert a message row.  Returns the new message UUID."""
    mid = str(uuid.uuid4())
    sources_json = json.dumps(sources) if sources else None
    now = _now_iso()
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute(
            """
            INSERT INTO messages
                (id, conversation_id, role, content, thinking, sources_json,
                 token_count, created_at)
            VALUES (?,?,?,?,?,?,?,?)
            """,
            (mid, conversation_id, role, content, thinking, sources_json, token_count, now),
        )
        await db.commit()
    return mid


async def get_messages(
    conversation_id: str,
    limit: int = 20,
    newest_first: bool = True,
) -> list[dict[str, Any]]:
    """
    Return messages for a conversation.
    newest_first=True  → newest rows first (for context-window trimming).
    newest_first=False → chronological order (for API display).
    """
    order = "DESC" if newest_first else "ASC"
    async with aiosqlite.connect(DB_PATH) as db:
        db.row_factory = aiosqlite.Row
        async with db.execute(
            f"""
            SELECT id, conversation_id, role, content, thinking,
                   sources_json, token_count, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY created_at {order}
            LIMIT ?
            """,
            (conversation_id, limit),
        ) as cur:
            rows = await cur.fetchall()

    result = []
    for r in rows:
        d = dict(r)
        if d["sources_json"]:
            try:
                d["sources"] = json.loads(d["sources_json"])
            except json.JSONDecodeError:
                d["sources"] = []
        else:
            d["sources"] = []
        del d["sources_json"]
        result.append(d)
    return result


async def upsert_conversation_and_messages(
    conversation_id: str | None,
    user_content: str,
    assistant_content: str,
    thinking: str | None,
    sources: list[dict],
    user_token_count: int,
    assistant_token_count: int,
) -> str:
    """
    Full write for one chat turn:
      1. Create conversation if it doesn't exist yet.
      2. Save user message.
      3. Save assistant message.
      4. Touch updated_at.
    Returns the conversation_id (in case a new one was created).
    """
    # Ensure conversation exists
    if conversation_id is None or await get_conversation(conversation_id) is None:
        cid = await create_conversation(user_content, conversation_id)
    else:
        cid = conversation_id

    await save_message(
        cid, "user", user_content, token_count=user_token_count
    )
    await save_message(
        cid,
        "assistant",
        assistant_content,
        thinking=thinking,
        sources=sources,
        token_count=assistant_token_count,
    )
    await touch_conversation(cid)
    return cid
