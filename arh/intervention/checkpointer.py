"""Durable per-episode environment checkpoints, one SQLite thread per episode.

A checkpoint is written only after a step passes verification, so the store
always holds the last *known-good* world state. Rollback restores from here.

**Deviation from CLAUDE.md, deliberate:** the spec says "SqliteSaver per
episode", i.e. LangGraph's own checkpointer. LangGraph checkpoints *graph state*
— the message list — and the message list is not what has to be undone. The
thing a bad step corrupts is the environment: a table written with the wrong
filter, a file appended twice, an order submitted early. LangGraph never sees
that state, so a SqliteSaver would faithfully restore the conversation while
leaving the corruption in place. Worse, restoring the messages is the *opposite*
of what 2509.09677 asks for: the failed attempt would come back with them, and
re-conditioning the model on its own error is the failure mode the intervention
is designed to avoid. So the environment is checkpointed here and the message
history is pruned forward (see rollback.py). Same SQLite dependency, correct
target.

The schema stays deliberately dumb — `(thread_id, step_index) -> json blob` —
because its only jobs are "give me the latest good state" and "let a human read
what the agent had actually built by step 7".
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS env_checkpoints (
    thread_id  TEXT    NOT NULL,
    step_index INTEGER NOT NULL,
    state      TEXT    NOT NULL,
    PRIMARY KEY (thread_id, step_index)
)
"""


class EpisodeCheckpointer:
    """Env-state checkpoints for one episode.

    Args:
        thread_id: the episode id — one thread per episode, per CLAUDE.md.
        db_path: SQLite file, or None for an in-memory database. Tests and the
            default runtime path use memory; a file is for post-hoc inspection
            of what an episode had built when it went wrong.
    """

    def __init__(self, thread_id: str, db_path: Path | str | None = None) -> None:
        self.thread_id = thread_id
        self.db_path = db_path
        if db_path is None:
            self.conn = sqlite3.connect(":memory:")
        else:
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(str(db_path))
        self.conn.execute(SCHEMA)
        self.conn.commit()
        self.n_saved = 0

    def save(self, step_index: int, env: Any) -> None:
        """Record the environment as verified-good at `step_index`."""
        self.conn.execute(
            "INSERT OR REPLACE INTO env_checkpoints VALUES (?, ?, ?)",
            (self.thread_id, step_index, json.dumps(env.checkpoint(), sort_keys=True)),
        )
        self.conn.commit()
        self.n_saved += 1

    def latest(self) -> tuple[int, dict] | None:
        """The highest-indexed checkpoint, or None if no step has passed yet."""
        row = self.conn.execute(
            "SELECT step_index, state FROM env_checkpoints "
            "WHERE thread_id = ? ORDER BY step_index DESC LIMIT 1",
            (self.thread_id,),
        ).fetchone()
        if row is None:
            return None
        return row[0], json.loads(row[1])

    def restore_into(self, env: Any) -> int | None:
        """Roll `env` back to the last verified state.

        Returns the restored step index, or None when nothing has been verified
        yet — in which case the caller is responsible for the initial state.
        """
        found = self.latest()
        if found is None:
            return None
        step_index, state = found
        env.restore(state)
        return step_index

    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> EpisodeCheckpointer:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
