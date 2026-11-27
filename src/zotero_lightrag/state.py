"""Which Zotero attachments have been handed to LightRAG.

LightRAG owns processing state; this table only remembers the mapping
attachment -> uploaded document so "new in Zotero" can be computed and a
LightRAG document can be traced back to its Zotero item.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SKIPPED = "skipped"  # deliberately not ingested (baseline)
UPLOADED = "uploaded"  # accepted by LightRAG, status not refreshed yet

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    attachment_key TEXT PRIMARY KEY,
    item_key       TEXT NOT NULL,
    name           TEXT NOT NULL,
    title          TEXT NOT NULL DEFAULT '',
    citation       TEXT NOT NULL DEFAULT '',
    track_id       TEXT NOT NULL DEFAULT '',
    doc_id         TEXT NOT NULL DEFAULT '',
    status         TEXT NOT NULL,
    error          TEXT NOT NULL DEFAULT '',
    added_at       TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class State:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        self.db.close()

    def known_keys(self) -> set[str]:
        return {row[0] for row in self.db.execute("SELECT attachment_key FROM documents")}

    def record(self, attachment, status: str, track_id: str = "", error: str = "") -> None:
        now = _now()
        self.db.execute(
            "INSERT INTO documents (attachment_key, item_key, name, title, citation, track_id,"
            " status, error, added_at, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)"
            " ON CONFLICT(attachment_key) DO UPDATE SET name=excluded.name, track_id=excluded.track_id,"
            " status=excluded.status, error=excluded.error, updated_at=excluded.updated_at",
            (
                attachment.key,
                attachment.item_key,
                attachment.upload_name,
                attachment.title,
                attachment.citation,
                track_id,
                status,
                error,
                now,
                now,
            ),
        )
        self.db.commit()

    def refresh(self, lightrag_docs: list[dict]) -> None:
        """Mirror LightRAG's status for every uploaded document, matched by name."""
        by_name = {doc["file_path"]: doc for doc in lightrag_docs}
        rows = self.db.execute("SELECT attachment_key, name FROM documents WHERE status != ?", (SKIPPED,))
        for key, name in rows.fetchall():
            doc = by_name.get(name)
            if doc is None:
                continue
            self.db.execute(
                "UPDATE documents SET status=?, doc_id=?, error=?, updated_at=? WHERE attachment_key=?",
                (str(doc["status"]).lower(), doc["id"], doc.get("error_msg") or "", _now(), key),
            )
        self.db.commit()

    def forget(self, keys: list[str]) -> None:
        self.db.executemany("DELETE FROM documents WHERE attachment_key=?", [(k,) for k in keys])
        self.db.commit()

    def rows(self, status: str | None = None) -> list[sqlite3.Row]:
        query, args = "SELECT * FROM documents", ()
        if status:
            query, args = query + " WHERE status = ?", (status.lower(),)
        return self.db.execute(query + " ORDER BY added_at DESC, name", args).fetchall()

    def counts(self) -> dict[str, int]:
        rows = self.db.execute("SELECT status, COUNT(*) FROM documents GROUP BY status ORDER BY status")
        return dict(rows.fetchall())

    def by_name(self, name: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM documents WHERE name = ?", (name,)).fetchone()
