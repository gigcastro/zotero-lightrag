"""Find Zotero attachments LightRAG has not seen yet and hand them over."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .config import Config
from .lightrag import Client, LightRAGError
from .state import SKIPPED, UPLOADED, State
from .zotero import Attachment, ZoteroLibrary


@dataclass
class SyncResult:
    candidates: int = 0  # new attachments matching the filters
    uploaded: list[Attachment] = field(default_factory=list)
    skipped: list[Attachment] = field(default_factory=list)
    missing: list[Attachment] = field(default_factory=list)  # file not on disk
    failed: list[tuple[Attachment, str]] = field(default_factory=list)

    @property
    def remaining(self) -> int:
        handled = len(self.uploaded) + len(self.skipped) + len(self.missing) + len(self.failed)
        return self.candidates - handled


def new_attachments(
    cfg: Config, state: State, collections: list[str] | None = None, items: list[str] | None = None
) -> list[Attachment]:
    """Attachments matching the configured filters that are not in the state yet.

    ``items`` narrows the result to the given Zotero item or attachment keys.
    """
    known = state.known_keys()
    with ZoteroLibrary(cfg.zotero_dir) as library:
        found = library.attachments(
            libraries=cfg.libraries,
            collections=collections if collections else cfg.collections,
            content_types=cfg.content_types,
            added_after=cfg.added_after,
        )
    wanted = set(items or [])
    return [a for a in found if a.key not in known and (not wanted or wanted & {a.key, a.item_key})]


def sync(
    cfg: Config,
    state: State,
    client: Client | None,
    limit: int | None = None,
    collections: list[str] | None = None,
    dry_run: bool = False,
    mark_skipped: bool = False,
    items: list[str] | None = None,
) -> SyncResult:
    """Upload up to ``limit`` new attachments (newest first).

    ``mark_skipped`` records every new attachment as skipped instead: a
    baseline, after which only documents added later are picked up.
    """
    candidates = new_attachments(cfg, state, collections, items)
    result = SyncResult(candidates=len(candidates))
    for attachment in candidates:
        if mark_skipped:
            if not dry_run:
                state.record(attachment, SKIPPED)
            result.skipped.append(attachment)
            continue
        if limit is not None and len(result.uploaded) >= limit:
            break
        if not attachment.exists:
            result.missing.append(attachment)  # not recorded: retried once the file syncs
            continue
        if dry_run:
            result.uploaded.append(attachment)
            continue
        try:
            answer = client.upload(attachment.path, attachment.upload_name, attachment.content_type)
        except LightRAGError as exc:
            if "HTTP 409" in str(exc) and "already contains" in str(exc):
                # Same name already in LightRAG (state file lost?): adopt it.
                state.record(attachment, UPLOADED)
                result.uploaded.append(attachment)
                continue
            result.failed.append((attachment, str(exc)))
            if "not reachable" in str(exc) or "HTTP 409" in str(exc) or "HTTP 429" in str(exc):
                break  # server down or refusing uploads: stop, retry on the next run
            continue
        state.record(attachment, UPLOADED, track_id=answer.get("track_id", ""))
        result.uploaded.append(attachment)
    return result


def refresh(state: State, client: Client) -> None:
    state.refresh(client.documents())


# Errors that say "try again later" rather than "this document is broken".
# Status codes are matched as whole words, and not inside a chunk counter such
# as "C[2/429]": errors also carry hex document ids and chunk positions.
_STATUS = r"(?<![/\[])\b(%s)\b(?!\])"
TRANSIENT = re.compile(
    _STATUS % "429|500|502|503|504" + r"|resource.exhausted|rate.?limit|overloaded|unavailable"
    r"|deadline|time(d)?.?out|connection|empty content",
    re.IGNORECASE,
)

# Errors that say "the provider account refuses the call": a spending cap or
# quota that was reached, credits that ran out, billing or access that is not
# in order. Waiting does not cure them, but the document is fine and a retry
# works once the account is. Matched on the HTTP status and on wording that
# providers share, never on one provider's own error codes.
ACCOUNT = re.compile(
    _STATUS % "401|402|403" + r"|permission.?(denied|error)|access.?denied|forbidden"
    r"|unauthori[sz]ed|unauthenticated|quota|billing|spend(ing)?.?(cap|limit)|credit.?balance"
    r"|insufficient.?(credits?|funds|balance)|payment.?required",
    re.IGNORECASE,
)


def account_refusals(rows: list) -> list:
    """The rows whose error is the provider account refusing calls (cap, credits, access)."""
    return [row for row in rows if ACCOUNT.search(row["error"])]


def retryable_failures(state: State, client: Client) -> list:
    """Failed documents worth another attempt: the provider failed, not the document.

    Covers hiccups (rate limit, outage, timeout) and account refusals (spending
    cap, exhausted credits, permission denied).
    """
    refresh(state, client)
    return [row for row in state.rows("failed") if TRANSIENT.search(row["error"]) or ACCOUNT.search(row["error"])]


def busy(client: Client) -> bool:
    return bool(client.pipeline_status().get("busy")) or client.active_documents() > 0


def removed_from_zotero(cfg: Config, state: State) -> list:
    """State rows whose attachment no longer exists in Zotero (deleted or trashed)."""
    with ZoteroLibrary(cfg.zotero_dir) as library:
        present = {a.key for a in library.attachments(libraries=["*"], content_types=cfg.content_types)}
    return [row for row in state.rows() if row["attachment_key"] not in present]


def outdated(state: State, client: Client) -> list:
    """Processed or failed documents the running server would parse differently today.

    LightRAG records the parser engine and the process options each document
    went through; they are compared with what the server's LIGHTRAG_PARSER
    rules give for the same file now. A failed document keeps its old options
    when retried, so it is listed too.
    """
    from lightrag.parser.routing import decode_parse_engine, resolve_file_parser_directives

    rules = client.health()["configuration"]["parser_routing"]
    docs = client.documents()
    state.refresh(docs)
    stale = set()
    for doc in docs:
        used = doc.get("metadata") or {}
        then = decode_parse_engine(used.get("parse_engine") or "")[0], used.get("process_options") or ""
        now = resolve_file_parser_directives(doc["file_path"], parser_rules=rules, require_external_endpoint=False)
        if then != now:
            stale.add(doc["id"])
    return [row for row in state.rows() if row["status"] in ("processed", "failed") and row["doc_id"] in stale]


def reingest(cfg: Config, state: State, client: Client, rows: list) -> SyncResult:
    """Delete the documents from LightRAG and upload their Zotero files again.

    LightRAG keeps its LLM cache on deletion, so a chunk the parser reproduces
    character for character is not sent to the LLM a second time.
    """
    with ZoteroLibrary(cfg.zotero_dir) as library:
        in_zotero = {a.key: a for a in library.attachments(libraries=["*"], content_types=cfg.content_types)}
    doc_ids = {row["attachment_key"]: row["doc_id"] for row in rows}
    found = [in_zotero[key] for key in doc_ids if key in in_zotero]  # gone from Zotero: left to `prune`
    result = SyncResult(candidates=len(found), missing=[a for a in found if not a.exists])
    ready = [a for a in found if a.exists]
    if not ready:
        return result
    answer = client.delete_documents([doc_ids[a.key] for a in ready])
    if answer.get("status") != "deletion_started":
        raise LightRAGError(answer.get("message") or "LightRAG did not start the deletion.")
    while client.pipeline_status().get("busy"):
        time.sleep(5)
    kept = {doc["id"] for doc in client.documents()}
    for attachment in ready:
        if doc_ids[attachment.key] in kept:
            result.failed.append((attachment, "LightRAG did not delete it (`zotrag server logs`)"))
            continue
        state.forget([attachment.key])  # a new document from here on, also for `zotrag sync`
        try:
            answer = client.upload(attachment.path, attachment.upload_name, attachment.content_type)
        except LightRAGError as exc:
            result.failed.append((attachment, str(exc)))
            continue
        state.record(attachment, UPLOADED, track_id=answer.get("track_id", ""))
        result.uploaded.append(attachment)
    return result
