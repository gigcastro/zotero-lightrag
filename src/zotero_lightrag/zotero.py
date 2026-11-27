"""Read-only access to the local Zotero library.

Zotero keeps an exclusive lock on ``zotero.sqlite`` while it runs, so the
database is copied to a temporary directory and the copy is queried. Nothing
is ever written to the Zotero data directory.
"""

from __future__ import annotations

import re
import shutil
import sqlite3
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path

# itemAttachments.linkMode: 0 imported file, 1 imported URL, 2 linked file, 3 linked URL
FILE_LINK_MODES = (0, 1, 2)


@dataclass(frozen=True)
class Attachment:
    key: str  # Zotero key of the attachment item
    item_key: str  # key of the bibliographic parent (the attachment itself if standalone)
    library: str
    title: str
    creators: tuple[str, ...]
    year: str
    date_added: str
    content_type: str
    path: Path | None  # resolved file, None when it cannot be located

    @property
    def exists(self) -> bool:
        return self.path is not None and self.path.is_file()

    @property
    def citation(self) -> str:
        if not self.creators:
            who = ""
        elif len(self.creators) == 1:
            who = self.creators[0]
        elif len(self.creators) == 2:
            who = f"{self.creators[0]} and {self.creators[1]}"
        else:
            who = f"{self.creators[0]} et al."
        return " ".join(part for part in (who, self.year) if part)

    @property
    def upload_name(self) -> str:
        """Document name in LightRAG: readable in citations, unique via the key."""
        suffix = self.path.suffix.lower() if self.path else ".pdf"
        label = " - ".join(part for part in (self.citation, self.title) if part) or "Untitled"
        return f"{_safe(label)[:110].rstrip(' .-')} ({self.key}){suffix}"

    @property
    def zotero_uri(self) -> str:
        return f"zotero://select/library/items/{self.item_key}"


def _safe(text: str) -> str:
    """Keep a filename LightRAG accepts: no path separators, colons or brackets."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c if (c.isalnum() or c in " -_,.()&'") else " " for c in text)
    return re.sub(r"\s+", " ", text).strip()


class ZoteroLibrary:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir).expanduser()
        self.db_path = self.data_dir / "zotero.sqlite"
        if not self.db_path.is_file():
            raise FileNotFoundError(f"No Zotero database at {self.db_path}")
        self._tmp = tempfile.TemporaryDirectory(prefix="zotrag-")
        for suffix in ("", "-wal", "-journal"):
            source = Path(f"{self.db_path}{suffix}")
            if source.exists():
                shutil.copy2(source, Path(self._tmp.name) / source.name)
        self.db = sqlite3.connect(Path(self._tmp.name) / "zotero.sqlite")
        self.db.row_factory = sqlite3.Row

    def close(self) -> None:
        self.db.close()
        self._tmp.cleanup()

    def __enter__(self) -> "ZoteroLibrary":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------ lookups

    def libraries(self) -> dict[int, str]:
        """libraryID -> name ("user" for the personal library)."""
        names = {row["libraryID"]: "user" for row in self.db.execute("SELECT libraryID FROM libraries WHERE type='user'")}
        for row in self.db.execute("SELECT libraryID, name FROM groups"):
            names[row["libraryID"]] = row["name"]
        return names

    def collections(self) -> list[tuple[str, str, int]]:
        """(library, full collection path, attachment-bearing item count)."""
        libraries = self.libraries()
        rows = self.db.execute(
            "SELECT c.collectionID, c.collectionName, c.parentCollectionID, c.libraryID,"
            " (SELECT COUNT(*) FROM collectionItems ci WHERE ci.collectionID = c.collectionID) AS n"
            " FROM collections c"
        ).fetchall()
        by_id = {row["collectionID"]: row for row in rows}

        def path(row) -> str:
            parent = by_id.get(row["parentCollectionID"])
            return f"{path(parent)}/{row['collectionName']}" if parent else row["collectionName"]

        return sorted((libraries.get(r["libraryID"], "?"), path(r), r["n"]) for r in rows)

    def _collection_items(self, names: list[str]) -> set[int]:
        """Item IDs in the named collections or any of their sub-collections."""
        rows = self.db.execute("SELECT collectionID, collectionName, parentCollectionID FROM collections").fetchall()
        wanted = {n.strip().lower() for n in names}
        selected = {r["collectionID"] for r in rows if r["collectionName"].strip().lower() in wanted}
        unknown = wanted - {r["collectionName"].strip().lower() for r in rows}
        if unknown:
            raise ValueError(f"Unknown Zotero collection(s): {', '.join(sorted(unknown))}")
        grew = True
        while grew:
            children = {r["collectionID"] for r in rows if r["parentCollectionID"] in selected}
            grew = not children <= selected
            selected |= children
        marks = ",".join("?" * len(selected))
        query = f"SELECT itemID FROM collectionItems WHERE collectionID IN ({marks})"
        return {row[0] for row in self.db.execute(query, tuple(selected))}

    def _field(self, name: str) -> dict[int, str]:
        rows = self.db.execute(
            "SELECT d.itemID, v.value FROM itemData d"
            " JOIN itemDataValues v ON v.valueID = d.valueID"
            " JOIN fieldsCombined f ON f.fieldID = d.fieldID WHERE f.fieldName = ?",
            (name,),
        )
        return {row[0]: row[1] for row in rows}

    def _creators(self) -> dict[int, list[str]]:
        creators: dict[int, list[str]] = {}
        rows = self.db.execute(
            "SELECT ic.itemID, c.lastName, c.firstName FROM itemCreators ic"
            " JOIN creators c ON c.creatorID = ic.creatorID ORDER BY ic.itemID, ic.orderIndex"
        )
        for item_id, last, first in rows:
            creators.setdefault(item_id, []).append(last or first or "")
        return creators

    def _resolve(self, key: str, link_mode: int, raw: str | None) -> Path | None:
        if not raw:
            return None
        if raw.startswith("storage:"):
            return self.data_dir / "storage" / key / raw[len("storage:") :]
        if raw.startswith("attachments:"):
            base = self._base_attachment_path()
            return base / raw[len("attachments:") :] if base else None
        return Path(raw) if link_mode == 2 else None

    def _base_attachment_path(self) -> Path | None:
        for prefs in Path("~/.zotero/zotero").expanduser().glob("*/prefs.js"):
            match = re.search(
                r'user_pref\("extensions\.zotero\.baseAttachmentPath",\s*"([^"]+)"\)',
                prefs.read_text(errors="ignore"),
            )
            if match:
                return Path(match.group(1))
        return None

    # -------------------------------------------------------- attachments

    def attachments(
        self,
        libraries: list[str] | None = None,
        collections: list[str] | None = None,
        content_types: list[str] | None = None,
        added_after: str = "",
    ) -> list[Attachment]:
        """File attachments matching the filters, newest first."""
        content_types = content_types or ["application/pdf"]
        library_names = self.libraries()
        wanted_libraries = {name.lower() for name in (libraries or ["user"])}
        in_collections = self._collection_items(collections) if collections else None
        titles, dates, creators = self._field("title"), self._field("date"), self._creators()

        marks = ",".join("?" * len(content_types))
        rows = self.db.execute(
            f"""
            SELECT a.itemID, a.parentItemID, a.linkMode, a.contentType, a.path,
                   i.key, i.dateAdded, i.libraryID, p.key AS parentKey
            FROM itemAttachments a
            JOIN items i ON i.itemID = a.itemID
            LEFT JOIN items p ON p.itemID = a.parentItemID
            WHERE a.linkMode IN (0, 1, 2)
              AND a.contentType IN ({marks})
              AND a.itemID NOT IN (SELECT itemID FROM deletedItems)
              AND (a.parentItemID IS NULL OR a.parentItemID NOT IN (SELECT itemID FROM deletedItems))
            ORDER BY i.dateAdded DESC, i.key
            """,
            tuple(content_types),
        ).fetchall()

        found = []
        for row in rows:
            library = library_names.get(row["libraryID"], str(row["libraryID"]))
            if "*" not in wanted_libraries and library.lower() not in wanted_libraries:
                continue
            owner = row["parentItemID"] or row["itemID"]
            if in_collections is not None and owner not in in_collections:
                continue
            if added_after and row["dateAdded"][:10] < added_after:
                continue
            path = self._resolve(row["key"], row["linkMode"], row["path"])
            title = titles.get(owner) or (path.stem if path else "")
            year = re.search(r"\d{4}", dates.get(owner, ""))
            found.append(
                Attachment(
                    key=row["key"],
                    item_key=row["parentKey"] or row["key"],
                    library=library,
                    title=title,
                    creators=tuple(c for c in creators.get(owner, []) if c),
                    year=year.group(0) if year else "",
                    date_added=row["dateAdded"],
                    content_type=row["contentType"],
                    path=path,
                )
            )
        return found
