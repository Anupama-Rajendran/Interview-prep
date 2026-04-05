"""
src/orchestration/checkpointer.py
═══════════════════════════════════════════════════════════════════════════════
Checkpoint utilities for session recovery.

LangGraph handles the heavy lifting (SQLite persistence after every node),
but this module provides helper functions the orchestrator and app.py can
use to inspect, list, and surgically repair checkpoint state.

Key use cases:
  1. List all saved sessions (admin / debug view)
  2. Inspect what node a crashed session was on
  3. Manually patch a corrupted state field without re-running the graph
  4. Purge old sessions to keep the DB lean
═══════════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import os
import sqlite3
import json
from datetime import datetime, timedelta
from typing import Optional

import structlog

logger = structlog.get_logger()

DB_PATH = os.getenv("CHECKPOINT_DB_PATH", "./checkpoints.db")


def _connect() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH)


def list_sessions(limit: int = 50) -> list[dict]:
    """
    Return metadata for the most recent sessions stored in the checkpoint DB.

    Each entry contains: session_id, status, created_at, current_agent, failed_agents
    """
    try:
        conn = _connect()
        cursor = conn.execute(
            "SELECT thread_id, checkpoint FROM checkpoints ORDER BY rowid DESC LIMIT ?",
            (limit,)
        )
        rows = cursor.fetchall()
        conn.close()

        sessions = []
        for thread_id, blob in rows:
            try:
                data = json.loads(blob) if isinstance(blob, str) else {}
                channel_values = data.get("channel_values", {})
                sessions.append({
                    "session_id": thread_id,
                    "status": channel_values.get("status", "unknown"),
                    "created_at": channel_values.get("created_at", ""),
                    "current_agent": channel_values.get("current_agent", ""),
                    "failed_agents": channel_values.get("failed_agents", []),
                    "mode": channel_values.get("mode", ""),
                })
            except Exception:
                sessions.append({"session_id": thread_id, "status": "unreadable"})

        return sessions

    except Exception as e:
        logger.error("list_sessions_failed", error=str(e))
        return []


def inspect_session(session_id: str) -> Optional[dict]:
    """
    Load and return the raw checkpoint state for a given session_id.
    Useful for debugging exactly what state an agent crashed in.
    """
    try:
        conn = _connect()
        cursor = conn.execute(
            "SELECT checkpoint FROM checkpoints WHERE thread_id = ? ORDER BY rowid DESC LIMIT 1",
            (session_id,)
        )
        row = cursor.fetchone()
        conn.close()

        if not row:
            return None

        blob = row[0]
        data = json.loads(blob) if isinstance(blob, str) else {}
        return data.get("channel_values", {})

    except Exception as e:
        logger.error("inspect_session_failed", session_id=session_id, error=str(e))
        return None


def patch_session_field(session_id: str, field: str, value) -> bool:
    """
    Surgically update a single field in a session's checkpoint.

    USE WITH CAUTION — this bypasses LangGraph's state management.
    Intended for manual recovery of corrupted sessions.

    Example:
        patch_session_field("sess-123", "retry_count", 0)
    """
    try:
        conn = _connect()
        cursor = conn.execute(
            "SELECT rowid, checkpoint FROM checkpoints WHERE thread_id = ? ORDER BY rowid DESC LIMIT 1",
            (session_id,)
        )
        row = cursor.fetchone()
        if not row:
            logger.warning("patch_session_not_found", session_id=session_id)
            conn.close()
            return False

        rowid, blob = row
        data = json.loads(blob) if isinstance(blob, str) else {}
        channel_values = data.get("channel_values", {})
        channel_values[field] = value
        data["channel_values"] = channel_values

        conn.execute(
            "UPDATE checkpoints SET checkpoint = ? WHERE rowid = ?",
            (json.dumps(data), rowid)
        )
        conn.commit()
        conn.close()
        logger.info("session_field_patched", session_id=session_id, field=field)
        return True

    except Exception as e:
        logger.error("patch_session_failed", error=str(e))
        return False


def purge_old_sessions(older_than_days: int = 30) -> int:
    """
    Delete sessions older than the specified number of days.
    Returns the count of deleted sessions.
    """
    cutoff = (datetime.utcnow() - timedelta(days=older_than_days)).isoformat()
    try:
        conn = _connect()
        conn.execute(
            "DELETE FROM checkpoints WHERE thread_id IN ("
            "  SELECT DISTINCT thread_id FROM checkpoints WHERE checkpoint LIKE ?"
            ")",
            (f'%"created_at": "{cutoff[:10]}%',)
        )
        deleted = conn.total_changes
        conn.commit()
        conn.close()
        logger.info("sessions_purged", count=deleted, older_than_days=older_than_days)
        return deleted
    except Exception as e:
        logger.error("purge_failed", error=str(e))
        return 0
