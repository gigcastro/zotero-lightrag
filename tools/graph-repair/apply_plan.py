"""Apply a naming plan to a zotrag instance's graph, offline and in one batch.

    python tools/graph-repair/apply_plan.py --home <instance> \\
        --candidates candidates.json --plan plan.json [--dry-run] [--no-backup]

Why offline: every LightRAG graph edit saves the whole graph and vector stores
(~1.3 GB here) before it returns, ~13 s per call, and a repair is thousands of
calls. This script runs the same calls in one process with the server stopped
and saves once at the end.

What runs is LightRAG's own code, not a reimplementation:

- The application is built by ``lightrag.api.lightrag_server.create_app`` from
  the instance's ``.env``, exactly as ``lightrag-server`` builds it, so storages,
  workspace and embedding model are the server's.
- Each operation is a request to that application's graph endpoints
  (/graph/entity/edit, /graph/entity/create, /graph/relation/create,
  /graph/entity/delete, /graph/entities/merge), sent in-process through ASGI.
  The endpoints validate the request and call LightRAG's
  acreate_entity / acreate_relation / aedit_entity / adelete_by_entity /
  amerge_entities.
- The only change: ``lightrag.utils_graph._persist_graph_updates`` and
  ``_commit_graph_or_raise``, the two functions through which those operations
  save to disk, record which storages they were given instead of saving. After
  the last operation the original ``_persist_graph_updates`` runs once on them.

If an operation fails, the process exits without saving anything and without
LightRAG's shutdown (which would save pending vectors): the files on disk stay
as they were. A failure during the final save is recovered from the backup the
script takes first.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import read_json  # noqa: E402
from plan_ops import PlanError, build_ops, summary  # noqa: E402

TESTED_LIGHTRAG = "1.5.8"
PERSIST_ARGS = (
    "entities_vdb",
    "relationships_vdb",
    "chunk_entity_relation_graph",
    "entity_chunks_storage",
    "relation_chunks_storage",
)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", file=sys.stderr, flush=True)


def snapshot(cfg) -> Path:
    """rag_storage/ and state.sqlite as a .tar.gz next to the instance."""
    folder = cfg.home.parent / f"{cfg.home.name}-backups"
    folder.mkdir(exist_ok=True)
    archive = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-before-graph-repair.tar.gz"
    part = archive.with_name(archive.name + ".part")
    with tarfile.open(part, "w:gz", compresslevel=6) as tar:
        for name in ("rag_storage", "state.sqlite"):
            if (cfg.home / name).exists():
                tar.add(cfg.home / name, arcname=name)
    part.rename(archive)
    return archive


class DeferredSaves:
    """Stand-ins for LightRAG's two save functions that only remember the storages."""

    def __init__(self):
        import lightrag.utils_graph as ug

        self.module = ug
        self.persist = ug._persist_graph_updates
        self.commit = ug._commit_graph_or_raise
        self.storages: dict[str, object] = {}
        self.calls = 0

    def _remember(self, key: str, storage) -> None:
        if storage is None:
            return
        known = self.storages.setdefault(key, storage)
        if known is not storage:
            raise RuntimeError(f"two different {key} instances: refusing to guess which one to save")

    async def _deferred_persist(self, entities_vdb=None, relationships_vdb=None, chunk_entity_relation_graph=None,
                                entity_chunks_storage=None, relation_chunks_storage=None, context="Graph update"):
        self.calls += 1
        for key, value in zip(PERSIST_ARGS, (entities_vdb, relationships_vdb, chunk_entity_relation_graph,
                                             entity_chunks_storage, relation_chunks_storage)):
            self._remember(key, value)

    async def _deferred_commit(self, chunk_entity_relation_graph, context):
        self.calls += 1
        self._remember("chunk_entity_relation_graph", chunk_entity_relation_graph)

    def __enter__(self):
        self.module._persist_graph_updates = self._deferred_persist
        self.module._commit_graph_or_raise = self._deferred_commit
        return self

    def __exit__(self, *exc):
        self.module._persist_graph_updates = self.persist
        self.module._commit_graph_or_raise = self.commit

    async def save(self) -> None:
        """LightRAG's own save, once, on every storage the operations touched."""
        await self.persist(**self.storages, context="graph-repair batch")


def build_app(cfg):
    """The server's FastAPI application, built the way lightrag-server builds it."""
    os.chdir(cfg.home)  # LightRAG reads .env from the working directory
    cfg.render_env()
    sys.argv = ["lightrag-server"]
    from lightrag.api.config import global_args, initialize_config

    initialize_config()
    from lightrag.api.lightrag_server import create_app

    return create_app(global_args)


async def run(cfg, built, candidates: dict, log_path: Path) -> None:
    import httpx

    app = build_app(cfg)
    with DeferredSaves() as saves:
        async with app.router.lifespan_context(app):
            client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://graph-repair", timeout=None)
            await preflight(client, built, candidates)
            started = time.monotonic()
            with open(log_path, "a") as out:
                for i, op in enumerate(built.ops, 1):
                    response = await client.request(op.method, op.path, json=op.body)
                    entry = {**op.to_dict(), "status": response.status_code}
                    if response.status_code >= 400:
                        entry["response"] = response.text[:2000]
                        out.write(json.dumps(entry, ensure_ascii=False) + "\n")
                        out.flush()
                        log(f"FAILED at {i}/{len(built.ops)}: {op.method} {op.path} ({op.note}) -> "
                            f"{response.status_code} {response.text[:500]}")
                        log("Nothing was saved. Exiting without LightRAG's shutdown so it saves nothing either.")
                        os._exit(2)
                    out.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    if i % 200 == 0 or i == len(built.ops):
                        log(f"{i}/{len(built.ops)} operations ({time.monotonic() - started:.0f} s)")
            log(f"saving once ({saves.calls} saves deferred; embedding the new vectors happens here)...")
            await saves.save()
            log("saved")
            await check_after(client, built)


async def preflight(client, built, candidates: dict) -> None:
    """Stop before any change if the graph is not the one the plan was made for."""
    status = (await client.get("/documents/pipeline_status")).json()
    if status.get("busy"):
        raise SystemExit("the document pipeline is busy")
    labels = set((await client.get("/graph/label/list")).json())
    problems = []
    problems += [f"old entity missing: '{n}'" for n in sorted(built.old_names - labels)]
    problems += [f"new name already exists: '{n}'" for n in sorted(built.new_names & labels)]
    problems += [f"merge target missing: '{n}'" for n in sorted(built.merge_targets - labels - built.new_names)]
    by_name = {n["name"]: n for n in candidates["nodes"]}
    for name in sorted(built.old_names & labels):
        data = (await client.get("/graphs", params={"label": name, "max_depth": 1, "max_nodes": 5000})).json()
        live = {e["target"] if e["source"] == name else e["source"] for e in data["edges"] if name in (e["source"], e["target"])}
        planned = {e["neighbor"] for g in by_name[name]["papers"] for e in g["edges"]}
        if live != planned:
            problems.append(f"'{name}' changed since find_labels.py ({len(live)} edges now, {len(planned)} then)")
    if problems:
        for p in problems[:40]:
            log(p)
        raise SystemExit(f"preflight: {len(problems)} problem(s); nothing was changed")
    log(f"preflight ok: {len(built.old_names)} nodes to change, {len(built.new_names)} new names free")


async def check_after(client, built) -> None:
    labels = set((await client.get("/graph/label/list")).json())
    left = sorted(n for n in built.old_names if n in labels)
    missing = sorted(n for n in built.new_names - built.merged_away if n not in labels)
    missing += sorted(n for n in built.merge_targets if n not in labels)
    log(f"after: {len(left)} old names still present, {len(missing)} new names absent")
    for n in (left + missing)[:20]:
        log(f"  check: {n}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--home", type=Path, required=True, help="zotrag instance directory")
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="print the operations and stop")
    parser.add_argument("--no-backup", action="store_true", help="skip the snapshot (only for throwaway copies)")
    args = parser.parse_args()

    candidates, plan = read_json(args.candidates), read_json(args.plan)
    try:
        built = build_ops(plan, candidates)
    except PlanError as exc:
        raise SystemExit(f"plan error: {exc}")
    for w in built.warnings:
        log(f"warning: {w}")
    log(f"{len(built.ops)} operations: {summary(built)}")
    ops_file = args.plan.with_suffix(".ops.jsonl")
    ops_file.write_text("".join(json.dumps(op.to_dict(), ensure_ascii=False) + "\n" for op in built.ops))
    log(f"operations written to {ops_file}")
    if args.dry_run:
        return

    from importlib.metadata import version

    from zotero_lightrag.config import Config
    from zotero_lightrag.lightrag import server_pid

    if version("lightrag-hku") != TESTED_LIGHTRAG:
        raise SystemExit(
            f"written against lightrag-hku {TESTED_LIGHTRAG}, found {version('lightrag-hku')}: check that "
            "lightrag.utils_graph still saves only through _persist_graph_updates/_commit_graph_or_raise"
        )
    cfg = Config.load(args.home)
    if (pid := server_pid(cfg)) is not None:
        raise SystemExit(f"the server is running (pid {pid}): `ZOTRAG_HOME={cfg.home} zotrag server stop` first")
    if not args.no_backup:
        log("backing up rag_storage and state.sqlite...")
        log(f"backup: {snapshot(cfg)}")
    log_path = args.plan.with_suffix(".applied.jsonl")
    asyncio.run(run(cfg, built, candidates, log_path))
    log(f"done; log in {log_path}. Start the server: ZOTRAG_HOME={cfg.home} zotrag server start")


if __name__ == "__main__":
    main()
