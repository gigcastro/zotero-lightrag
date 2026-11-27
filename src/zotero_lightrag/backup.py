"""Carry an instance to another machine as one compressed file.

LightRAG has no backup tool of its own. With its default file-based storages
(JSON key-value stores, NanoVectorDB, NetworkX) everything it knows lives in
the instance directory, so a backup is a ``.tar.gz`` of the parts of that
directory that are not generated or bound to a running process::

    config.toml, secrets.env, profiles/   the configuration
    rag_storage/                          the knowledge graph, vectors, LLM cache
    inputs/                               uploaded files and parsed documents
    state.sqlite, paused                  the Zotero <-> LightRAG mapping, the pause mark

Left out: ``.env`` (regenerated for the new location), the pid file and logs.
Storages moved to a database server through ``[env]`` are not in the instance
directory and need that database's own dump.
"""

from __future__ import annotations

import io
import json
import tarfile
import time
from importlib.metadata import version
from pathlib import Path

from . import __version__
from .config import Config, ConfigError, set_zotero_dir
from .lightrag import LightRAGError, server_pid

MANIFEST = "backup.json"
CONTENTS = ("config.toml", "secrets.env", "profiles", "state.sqlite", "paused", "rag_storage", "inputs")


def create(cfg: Config, archive: Path) -> Path:
    """Write the instance to ``archive``. The server must be stopped: LightRAG
    rewrites its storage files while it runs, and a copy taken meanwhile can
    mix two moments of the graph."""
    if server_pid(cfg) is not None:
        raise LightRAGError("The server is running. Stop it first: `zotrag server stop`.")
    if archive.exists():
        raise ConfigError(f"{archive} already exists.")
    manifest = json.dumps(
        {
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "home": str(cfg.home),
            "zotero_lightrag": __version__,
            "lightrag": version("lightrag-hku"),
        },
        indent=2,
    ).encode()
    part = archive.with_name(archive.name + ".part")  # an interrupted run never leaves a half archive
    part.touch(mode=0o600)  # it may hold API keys
    with tarfile.open(part, "w:gz", compresslevel=6) as tar:
        info = tarfile.TarInfo(MANIFEST)
        info.size, info.mtime = len(manifest), int(time.time())
        tar.addfile(info, io.BytesIO(manifest))
        for name in CONTENTS:
            if (cfg.home / name).exists():
                tar.add(cfg.home / name, arcname=name)
    part.rename(archive)
    return archive


def restore(archive: Path, home: Path, zotero_dir: Path | None = None) -> tuple[Config, dict]:
    """Unpack ``archive`` into the empty directory ``home`` and make it a
    working instance there. Returns the configuration and the backup manifest."""
    home = home.expanduser().resolve()
    if home.exists() and any(home.iterdir()):
        raise ConfigError(f"{home} is not empty. Restore into a new directory (--home) or move it away first.")
    try:
        with tarfile.open(archive) as tar:
            first = tar.next()
            if first is None or first.name != MANIFEST:
                raise ConfigError(f"{archive} is not a zotrag backup.")
            manifest = json.load(tar.extractfile(first))
            tar.extractall(home, filter="data")
    except tarfile.TarError as exc:
        raise ConfigError(f"{archive} cannot be read as a zotrag backup: {exc}") from exc
    (home / MANIFEST).unlink()
    if zotero_dir:
        set_zotero_dir(home, zotero_dir)
    cfg = Config.load(home)
    if cfg.home != Path(manifest["home"]):
        _relocate(cfg, Path(manifest["home"]))
    cfg.render_env()
    return cfg, manifest


def _relocate(cfg: Config, old_home: Path) -> None:
    """Point LightRAG's parsed documents at this instance directory.

    The only machine-specific value in LightRAG's file storage is
    ``sidecar_location``: an absolute ``file://`` URI, kept with each document,
    to its parsed form under ``inputs/__parsed__``. LightRAG reads it whenever
    a document is chunked again (resume, retry), so it has to follow the move.
    """
    from lightrag.utils import load_json, write_json  # LightRAG's own storage reader/writer

    old, new = old_home.as_uri() + "/", cfg.home.as_uri() + "/"
    for path in (cfg.home / "rag_storage").rglob("kv_store_full_docs.json"):
        docs = load_json(str(path)) or {}
        for doc in docs.values():
            location = doc.get("sidecar_location") or ""
            if location.startswith(old):
                doc["sidecar_location"] = new + location[len(old) :]
        write_json(docs, str(path))
