"""``zotrag``: manage a LightRAG knowledge graph fed from Zotero."""

from __future__ import annotations

import subprocess
import time
import webbrowser
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Optional

import httpx
import typer
from rich.console import Console
from rich.markup import escape
from rich.table import Table

from . import config as cfgmod
from . import backup as backupmod
from . import lightrag, mcp as mcpmod, sync as syncmod
from .config import Config, ConfigError
from .lightrag import Client, LightRAGError
from .state import SKIPPED, State
from .zotero import ZoteroLibrary

app = typer.Typer(help=__doc__, no_args_is_help=True, pretty_exceptions_enable=False)
config_app = typer.Typer(help="Inspect and change the instance configuration.", no_args_is_help=True)
server_app = typer.Typer(help="Control the LightRAG server process.", no_args_is_help=True)
mcp_app = typer.Typer(help="Give MCP clients (Claude Code, VS Code...) access to the graph.", no_args_is_help=True)
app.add_typer(config_app, name="config")
app.add_typer(server_app, name="server")
app.add_typer(mcp_app, name="mcp")

out = Console()
err = Console(stderr=True)
_home: Path | None = None


@app.callback()
def main(
    home: Annotated[
        Optional[Path], typer.Option("--home", envvar="ZOTRAG_HOME", help="Instance directory.")
    ] = None,
):
    global _home
    _home = home


def run() -> None:
    try:
        app()
    except (ConfigError, LightRAGError, FileNotFoundError, ValueError) as exc:
        err.print(f"[red]error:[/red] {escape(str(exc))}")
        raise SystemExit(1)


def _cfg() -> Config:
    return Config.load(_home)


def _pairs(values: list[str]) -> dict[str, str]:
    pairs = {}
    for item in values:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ConfigError(f"--set expects KEY=VALUE, got '{item}'")
        pairs[key.strip()] = value
    return pairs


# -------------------------------------------------------------- setup


@app.command()
def init(
    llm: Annotated[str, typer.Option(help="LLM provider profile.")] = cfgmod.DEFAULT_PROFILES["llm"],
    embedding: Annotated[str, typer.Option(help="Embedding provider profile.")] = cfgmod.DEFAULT_PROFILES[
        "embedding"
    ],
    parser: Annotated[str, typer.Option(help="Document parser profile.")] = cfgmod.DEFAULT_PROFILES["parser"],
    rerank: Annotated[str, typer.Option(help="Reranker profile.")] = cfgmod.DEFAULT_PROFILES["rerank"],
    set_: Annotated[list[str], typer.Option("--set", help="LightRAG setting KEY=VALUE (repeatable).")] = [],
    zotero_dir: Annotated[Optional[Path], typer.Option(help="Zotero data directory.")] = None,
    force: Annotated[bool, typer.Option(help="Overwrite an existing config.toml.")] = False,
):
    """Create an instance: config.toml plus the generated LightRAG .env."""
    cfg = cfgmod.init_instance(
        _home or cfgmod.default_home(),
        {"llm": llm, "embedding": embedding, "parser": parser, "rerank": rerank},
        _pairs(set_),
        zotero_dir,
        force,
    )
    out.print(f"Instance created in [bold]{cfg.home}[/bold]")
    out.print(f"  profiles: llm={llm} embedding={embedding} parser={parser} rerank={rerank}")
    if missing := cfg.missing_required():
        out.print(f"[yellow]Still required:[/yellow] {', '.join(missing)} -> \\[env] in {cfg.config_file}")
    out.print("Next: `zotrag doctor`, then `zotrag server start` and `zotrag sync --dry-run`.")


@app.command()
def backup(
    archive: Annotated[
        Optional[Path], typer.Argument(help="File to write (default: zotero-lightrag-<date>.tar.gz, here).")
    ] = None,
):
    """Pack the instance into one compressed file, to load on another machine.

    The file holds the configuration (config.toml, secrets.env, own profiles),
    the knowledge graph (rag_storage/), the uploaded and parsed documents
    (inputs/) and the Zotero mapping (state.sqlite): everything `zotrag restore`
    needs to continue where this instance is. Stop the server first.
    """
    cfg = _cfg()
    archive = archive or Path(time.strftime("zotero-lightrag-%Y%m%d-%H%M%S.tar.gz"))
    with out.status(f"Compressing {cfg.home}..."):
        backupmod.create(cfg, archive)
    out.print(f"Wrote [bold]{archive}[/bold] ({archive.stat().st_size / 1e6:.0f} MB).")
    out.print("It includes your configuration, API keys in it too: keep the file private.")
    out.print("On the other machine: install zotero-lightrag, then `zotrag restore <file>`.")


@app.command()
def restore(
    archive: Annotated[Path, typer.Argument(help="File written by `zotrag backup`.")],
    zotero_dir: Annotated[Optional[Path], typer.Option(help="Zotero data directory on this machine.")] = None,
):
    """Create the instance from a `zotrag backup` file (the directory must be empty)."""
    cfg, manifest = backupmod.restore(archive, _home or cfgmod.default_home(), zotero_dir)
    out.print(f"Instance restored in [bold]{cfg.home}[/bold] (backup of {manifest['created']})")
    out.print(f"  profiles: {cfg.profiles}")
    if (installed := version("lightrag-hku")) != manifest["lightrag"]:
        out.print(f"[yellow]LightRAG here is {installed}, the backup was made with {manifest['lightrag']}.[/yellow]")
    if not cfg.zotero_dir.is_dir():
        out.print(
            f"[yellow]No Zotero data directory at {cfg.zotero_dir}.[/yellow]"
            f" Set \\[zotero] data_dir in {cfg.config_file}."
        )
    out.print(
        "Not in the backup: credentials kept outside the instance (cloud logins, environment variables),"
        " the MinerU or Ollama services (scripts/) and the MCP registration (`zotrag mcp install`)."
    )
    out.print("Next: `zotrag doctor`, then `zotrag server start`.")


@config_app.command("show")
def config_show(secrets: Annotated[bool, typer.Option(help="Print secret values.")] = False):
    """Print the effective LightRAG settings and where each one comes from."""
    cfg = _cfg()
    table = Table("setting", "value", "source")
    origin = {}
    for label, values in cfg.sources():
        origin.update({key: label for key in values})
    for key, value in cfg.lightrag_env().items():
        if not secrets and any(word in key for word in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            value = "***"
        table.add_row(key, escape(value), escape(origin.get(key, "instance")))
    out.print(table)


@config_app.command("render")
def config_render():
    """Regenerate the LightRAG .env from config.toml, profiles and secrets.env."""
    path = _cfg().render_env()
    out.print(f"Wrote {path}. Restart the server to apply: `zotrag server restart`.")


@config_app.command("profiles")
def config_profiles():
    """List available profiles; the selected ones are marked."""
    cfg = _cfg()
    for kind, names in cfgmod.available_profiles(cfg.home).items():
        out.print(f"[bold]{kind}[/bold]")
        for name in names:
            text = cfgmod.read_profile(kind, name, cfg.home)
            summary = next((l[1:].strip() for l in text.splitlines() if l.startswith("#")), "")
            mark = "[green]*[/green]" if cfg.profiles[kind] == name else " "
            out.print(f"  {mark} {name:<16} {summary}")


@config_app.command("use")
def config_use(
    llm: Annotated[Optional[str], typer.Option()] = None,
    embedding: Annotated[Optional[str], typer.Option()] = None,
    parser: Annotated[Optional[str], typer.Option()] = None,
    rerank: Annotated[Optional[str], typer.Option()] = None,
):
    """Switch provider profiles, e.g. `zotrag config use --llm claude`."""
    cfg = _cfg()
    chosen = {"llm": llm, "embedding": embedding, "parser": parser, "rerank": rerank}
    changes = {k: v for k, v in chosen.items() if v}
    if not changes:
        raise ConfigError("Nothing to change: pass --llm, --embedding, --parser and/or --rerank.")
    cfgmod.set_profiles(cfg, changes)
    out.print(f"Profiles now: {cfg.profiles}")
    _after_change(cfg)


@config_app.command("set")
def config_set(
    values: Annotated[list[str], typer.Argument(help="KEY=VALUE pairs.", show_default=False)] = [],
    unset: Annotated[list[str], typer.Option(help="Remove KEY from [env] (repeatable).")] = [],
):
    """Set LightRAG settings in [env] of config.toml, e.g. `zotrag config set MAX_GLEANING=0`."""
    cfg = _cfg()
    changes: dict[str, str | None] = {**_pairs(values), **{key: None for key in unset}}
    if not changes:
        raise ConfigError("Nothing to change: pass KEY=VALUE and/or --unset KEY.")
    cfgmod.set_env(cfg, changes)
    for key, value in changes.items():
        out.print(f"  {key} = {value}" if value is not None else f"  {key} removed", highlight=False)
    _after_change(cfg)


_REBUILD = (
    "With the server stopped, run in the instance directory either `lightrag-rebuild-vdb` (keeps the graph,"
    " re-embeds everything with the new model) or, if nothing worth keeping is ingested,"
    " `lightrag-clear-storage`."
)


def _after_change(cfg: Config) -> None:
    """Regenerate .env and say what the change still needs."""
    cfg.render_env()
    if reason := cfgmod.embedding_mismatch(cfg):
        out.print(f"[yellow]Embedding model changed:[/yellow] {reason}. LightRAG will refuse to start. {_REBUILD}")
    if missing := cfg.missing_required():
        out.print(f"[yellow]Still required:[/yellow] {', '.join(missing)}")
    out.print("Restart the server to apply: `zotrag server restart`.")


@app.command()
def doctor():
    """Check the Zotero library, the configuration and the server."""
    ok = True

    def check(label: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= passed
        mark = "[green]ok  [/green]" if passed else "[red]FAIL[/red]"
        out.print(f"{mark} {label}  [dim]{escape(detail)}[/dim]")

    cfg = _cfg()
    check("instance", True, str(cfg.home))
    try:
        with ZoteroLibrary(cfg.zotero_dir) as library:
            found = library.attachments(cfg.libraries, cfg.collections, cfg.content_types, cfg.added_after)
        present = sum(1 for a in found if a.exists)
        check("zotero library", True, f"{len(found)} matching attachments, {present} with a local file")
    except (FileNotFoundError, ValueError) as exc:
        check("zotero library", False, str(exc))
    try:
        check("lightrag-server", True, lightrag.server_binary())
    except LightRAGError as exc:
        check("lightrag-server", False, str(exc))
    try:
        missing = cfg.missing_required()
        check("profiles", not missing, f"missing: {', '.join(missing)}" if missing else str(cfg.profiles))
    except ConfigError as exc:
        check("profiles", False, str(exc))
    if refs := cfg.ant_references():
        try:
            _, expires = cfg.resolve_ant_credentials()
            left = f", token valid {(expires - time.time()) / 3600:.1f}h" if expires else ""
            profiles = sorted({p or "active" for p in refs.values()})
            check("ant login", True, f"{', '.join(refs)} from ant profile {', '.join(profiles)}{left}")
        except ConfigError as exc:
            check("ant login", False, str(exc))
    if reason := cfgmod.embedding_mismatch(cfg):
        check("embedding baseline", False, f"{reason}. {_REBUILD}")
    env = cfg.lightrag_env()
    if "mineru" in env.get("LIGHTRAG_PARSER", "") and env.get("MINERU_API_MODE") == "local":
        endpoint = env.get("MINERU_LOCAL_ENDPOINT", "http://127.0.0.1:8000")
        try:
            up = httpx.get(f"{endpoint}/health", timeout=5).status_code == 200
        except httpx.HTTPError:
            up = False
        check("mineru service", up, endpoint if up else f"{endpoint} not answering (scripts/setup-mineru.sh start)")
    if env.get("RERANK_BINDING", "null") != "null" and (endpoint := env.get("RERANK_BINDING_HOST", "")):
        url = httpx.URL(endpoint)
        if url.host in ("127.0.0.1", "localhost", "::1"):
            try:
                up = httpx.get(str(url.copy_with(path="/health", query=None)), timeout=5).status_code == 200
            except httpx.HTTPError:
                up = False
            check("reranker", up, endpoint if up else f"{endpoint} not answering (scripts/setup-reranker.sh start)")
    client = Client(cfg)
    if client.alive():
        health = client.health()
        conf = health.get("configuration", {})
        check(
            "server",
            True,
            f"{cfg.base_url} llm={conf.get('llm_model')} embedding={conf.get('embedding_model')}",
        )
        if (expires := lightrag.token_expires(cfg)) is not None:
            hours = (expires - time.time()) / 3600
            check(
                "server token",
                True,  # the server renews it itself; the "ant login" check says whether it can
                f"expires in {hours:.1f}h, renewed by the server before then"
                if hours > 0
                else "expired while idle: the server renews it from the `ant` login on its next LLM call",
            )
    else:
        check("server", lightrag.server_pid(cfg) is None, "not running (`zotrag server start`)")
    raise typer.Exit(0 if ok else 1)


# ------------------------------------------------------------- server


@server_app.command("start")
def server_start():
    """Start lightrag-server in the background for this instance."""
    cfg = _cfg()
    with out.status("Starting lightrag-server..."):
        pid = lightrag.start_server(cfg)
    out.print(f"LightRAG server running (pid {pid}) at {cfg.base_url}  -  WebUI: {cfg.base_url}/webui")


@server_app.command("stop")
def server_stop():
    """Stop the server. Interrupted documents resume on the next sync/retry."""
    out.print("Stopped." if lightrag.stop_server(_cfg()) else "Server was not running.")


@server_app.command("restart")
def server_restart():
    """Stop and start the server (applies configuration changes)."""
    lightrag.stop_server(_cfg())
    server_start()


@server_app.command("status")
def server_status():
    """Is the server process up and answering?"""
    cfg = _cfg()
    pid = lightrag.server_pid(cfg)
    alive = Client(cfg).alive()
    out.print(f"pid: {pid or '-'}   answering at {cfg.base_url}: {'yes' if alive else 'no'}")
    raise typer.Exit(0 if alive else 1)


@server_app.command("logs")
def server_logs(
    lines: Annotated[int, typer.Option("-n", help="Lines to show.")] = 40,
    follow: Annotated[bool, typer.Option("-f", help="Keep following the log.")] = False,
):
    """Show the server log."""
    cfg = _cfg()
    if follow:
        subprocess.call(["tail", "-n", str(lines), "-f", str(cfg.log_file)])
    else:
        out.print(lightrag.tail(cfg.log_file, lines), markup=False, highlight=False)


@app.command()
def ui():
    """Open the LightRAG WebUI (graph visualisation, documents, query)."""
    url = f"{_cfg().base_url}/webui"
    out.print(url)
    webbrowser.open(url)


# ------------------------------------------------------------- status


@app.command()
def status():
    """Server, pipeline, LightRAG documents and Zotero sync state at a glance."""
    cfg = _cfg()
    state = State(cfg.state_file)
    client = Client(cfg)
    out.print(f"[bold]instance[/bold]  {cfg.home}   profiles: {cfg.profiles}")
    if client.alive():
        conf = client.health().get("configuration", {})
        pipeline = client.pipeline_status()
        syncmod.refresh(state, client)
        out.print(
            f"[bold]server[/bold]    running at {cfg.base_url}"
            f"   llm={conf.get('llm_model')} embedding={conf.get('embedding_model')}"
        )
        flags = "busy" if pipeline.get("busy") else "idle"
        if pipeline.get("cancellation_requested"):
            flags += ", cancelling"
        if pipeline.get("recovery_required"):
            flags += f", RECOVERY REQUIRED ({pipeline.get('recovery_kind')})"
        out.print(f"[bold]pipeline[/bold]  {flags}   {pipeline.get('latest_message', '')[:110]}")
        counts = client.status_counts()
        out.print(f"[bold]lightrag[/bold]  {' '.join(f'{k}={v}' for k, v in counts.items()) or 'no documents'}")
    else:
        out.print("[bold]server[/bold]    [yellow]not running[/yellow]")
    if cfg.pause_file.exists():
        out.print("[bold]ingestion[/bold] [yellow]paused[/yellow] (`zotrag resume`)")
    counts = state.counts()
    out.print(f"[bold]zotero[/bold]    sent: {' '.join(f'{k}={v}' for k, v in counts.items()) or 'nothing yet'}")
    out.print(f"            new, not yet ingested: {len(syncmod.new_attachments(cfg, state))}")


@app.command()
def docs(
    status_: Annotated[
        Optional[str], typer.Option("--status", help="Only this status (processed, failed, skipped...).")
    ] = None,
):
    """List the Zotero documents sent to LightRAG, with status and errors."""
    cfg = _cfg()
    state = State(cfg.state_file)
    client = Client(cfg)
    if client.alive():
        syncmod.refresh(state, client)
    table = Table("status", "document", "zotero item", "error")
    for row in state.rows(status_):
        table.add_row(row["status"], escape(row["name"]), row["item_key"], escape(row["error"][:80]))
    out.print(table)


@app.command()
def collections():
    """List Zotero collections (names usable in `sync --collection`)."""
    with ZoteroLibrary(_cfg().zotero_dir) as library:
        table = Table("library", "collection", "items")
        for lib, path, count in library.collections():
            table.add_row(lib, path, str(count))
    out.print(table)


# ---------------------------------------------------------- ingestion

_ACCOUNT_HINT = (
    "{n} were refused by the provider account (spending cap or quota reached, no credits, permission"
    " denied). That does not clear by waiting: raise the cap, add credits or fix the access."
)


def _report(result: syncmod.SyncResult, dry_run: bool) -> None:
    verb = "would upload" if dry_run else "uploaded"
    for attachment in result.uploaded:
        out.print(f"  [green]{verb}[/green] {attachment.upload_name}", highlight=False)
    for attachment in result.missing:
        out.print(f"  [yellow]no local file[/yellow] {attachment.upload_name}", highlight=False)
    for attachment, reason in result.failed:
        out.print(f"  [red]failed[/red] {attachment.upload_name}: {reason}", highlight=False)
    out.print(
        f"{len(result.uploaded)} {verb}, {len(result.skipped)} marked skipped, {len(result.missing)} without a "
        f"local file, {len(result.failed)} failed, {result.remaining} new documents left for later runs."
    )


@app.command()
def sync(
    limit: Annotated[Optional[int], typer.Option(help="Max documents this run (default: \\[sync] limit).")] = None,
    all_: Annotated[bool, typer.Option("--all", help="No limit: upload every new document.")] = False,
    collection: Annotated[list[str], typer.Option(help="Only this collection (repeatable).")] = [],
    item: Annotated[list[str], typer.Option(help="Only this Zotero item/attachment key (repeatable).")] = [],
    dry_run: Annotated[bool, typer.Option(help="Show what would be uploaded.")] = False,
    mark_skipped: Annotated[
        bool, typer.Option(help="Do not ingest: mark all current documents as skipped (baseline).")
    ] = False,
    unskip: Annotated[bool, typer.Option(help="Forget skipped marks so those documents are new again.")] = False,
):
    """Upload Zotero documents LightRAG has not seen yet (newest first)."""
    cfg = _cfg()
    state = State(cfg.state_file)
    if unskip:
        keys = [row["attachment_key"] for row in state.rows(SKIPPED)]
        state.forget(keys)
        out.print(f"{len(keys)} skipped documents are candidates again.")
        return
    if cfg.pause_file.exists() and not (dry_run or mark_skipped):
        raise LightRAGError("Ingestion is paused. Run `zotrag resume` first.")
    client = None if (dry_run or mark_skipped) else Client(cfg)
    if client:
        client.health()  # fail early when the server is down
    cap = None if all_ else (limit if limit is not None else cfg.sync_limit)
    result = syncmod.sync(cfg, state, client, cap, collection, dry_run, mark_skipped, item)
    _report(result, dry_run)
    if result.uploaded and not dry_run:
        out.print("LightRAG is processing them: follow with `zotrag status` or the WebUI.")


@app.command()
def watch(
    interval: Annotated[int, typer.Option(help="Seconds between checks of the Zotero library.")] = 300,
    backlog: Annotated[bool, typer.Option(help="Also work through documents already in Zotero.")] = False,
    limit: Annotated[Optional[int], typer.Option(help="Documents per cycle (default: \\[sync] limit).")] = None,
):
    """Keep ingesting documents as they are added to Zotero (foreground loop).

    A new batch is uploaded only once LightRAG has finished the previous one,
    and documents that failed on a rate limit, an outage or a refusal by the
    provider account (spending cap, credits, permission) are re-queued first.
    """
    cfg = _cfg()
    if limit is not None:
        cfg.sync_limit = limit
    state = State(cfg.state_file)
    pending = len(syncmod.new_attachments(cfg, state))
    if pending > cfg.sync_limit and not backlog:
        raise LightRAGError(
            f"{pending} Zotero documents are not ingested yet. Choose one:\n"
            "  zotrag sync --mark-skipped   ignore them, ingest only future additions\n"
            "  zotrag watch --backlog       ingest all of them, a batch per cycle (LLM cost!)\n"
            "  set [sync] added_after in config.toml"
        )
    out.print(f"Watching {cfg.zotero_dir} every {interval}s (up to {cfg.sync_limit} documents per cycle). Ctrl-C stops.")
    client = Client(cfg)
    while True:
        try:
            if cfg.pause_file.exists():
                out.log("paused")
            elif syncmod.busy(client):
                out.log(f"LightRAG still processing ({client.active_documents()} documents queued or running)")
            elif failed := syncmod.retryable_failures(state, client):
                # The provider is refusing calls: finish these before adding more.
                client.reprocess_failed()
                out.log(f"re-queued {len(failed)} documents that failed on a rate limit, outage or account limit")
                if refused := syncmod.account_refusals(failed):
                    out.log(f"[yellow]{_ACCOUNT_HINT.format(n=len(refused))}[/yellow]")
            else:
                result = syncmod.sync(cfg, state, client, cfg.sync_limit)
                if result.uploaded or result.failed:
                    out.log(f"uploaded {len(result.uploaded)}, failed {len(result.failed)}, left {result.remaining}")
        except (LightRAGError, FileNotFoundError) as exc:
            out.log(f"[yellow]{escape(str(exc))}[/yellow]")
        try:
            time.sleep(interval)
        except KeyboardInterrupt:
            return


@app.command()
def pause():
    """Stop processing: cancel the running pipeline and hold new uploads."""
    cfg = _cfg()
    cfg.pause_file.touch()
    answer = Client(cfg).cancel_pipeline()
    out.print(f"Paused. {answer.get('message', '')}")
    out.print("In-flight documents finish their current LLM call, then wait as FAILED/PENDING for `zotrag resume`.")


@app.command()
def resume():
    """Lift the pause and re-queue interrupted or failed documents."""
    cfg = _cfg()
    cfg.pause_file.unlink(missing_ok=True)
    client = Client(cfg)
    out.print(f"Resumed. {client.reprocess_failed().get('message', '')}")


@app.command()
def retry(
    wait: Annotated[
        bool,
        typer.Option(
            "--wait",
            help="Keep re-queuing documents the provider refused (rate limit, outage, spending cap,"
            " credits, permission) until none are left.",
        ),
    ] = False,
    interval: Annotated[int, typer.Option(help="With --wait: seconds between checks.")] = 60,
    rounds: Annotated[int, typer.Option(help="With --wait: give up after this many retry rounds.")] = 30,
):
    """Give every FAILED document one more attempt (cached LLM work is reused).

    With --wait, repeat whenever the pipeline goes idle while documents are
    still failed because the provider refused the calls: a rate limit, outage
    or timeout, or the account itself (spending cap or quota reached, credits
    exhausted, permission denied). Run it after raising the cap or adding
    credits. Each round resumes from the chunks already extracted, and the
    pause between rounds grows (up to 30 minutes) while the provider keeps
    refusing.
    """
    cfg = _cfg()
    client = Client(cfg)
    if not wait:
        out.print(client.reprocess_failed().get("message", ""))
        return
    state = State(cfg.state_file)
    previous, stalled = None, 0
    try:
        for round_ in range(1, rounds + 1):
            while syncmod.busy(client):
                time.sleep(interval)
            failed = syncmod.retryable_failures(state, client)
            if not failed:
                out.log(f"No retryable documents left. {state.counts()}")
                return
            stalled = stalled + 1 if previous is not None and len(failed) >= previous else 0
            previous = len(failed)
            if stalled:
                delay = min(interval * 2**stalled, 1800)
                if refused := syncmod.account_refusals(failed):
                    out.log(f"[yellow]{_ACCOUNT_HINT.format(n=len(refused))}[/yellow]")
                out.log(f"no fewer failures than last round; waiting {delay}s before retrying")
                time.sleep(delay)
            if cfg.pause_file.exists():
                out.log("Ingestion is paused (`zotrag resume`); stopping.")
                return
            client.reprocess_failed()
            out.log(f"round {round_}/{rounds}: re-queued {len(failed)} documents")
            time.sleep(interval)  # let LightRAG pick them up before polling again
    except KeyboardInterrupt:
        return
    out.log(f"Stopped after {rounds} rounds; {previous} documents still failed. Run it again later.")


@app.command()
def reingest(
    item: Annotated[list[str], typer.Option(help="Only this Zotero item/attachment key (repeatable).")] = [],
    limit: Annotated[Optional[int], typer.Option(help="Max documents this run (default: \\[sync] limit).")] = None,
    yes: Annotated[bool, typer.Option("--yes", help="Actually delete and upload again.")] = False,
):
    """Ingest again the documents that went in under other parser settings.

    A changed parser profile (figures and equations now analysed, say) only
    reaches documents uploaded after it. This finds the processed and failed
    documents LightRAG would parse differently today, deletes them from
    LightRAG and uploads them again from Zotero, a batch per run. The LLM cache
    is kept, but it only answers for chunks whose text comes out of the parser
    unchanged: expect to pay for most of the extraction again, and try one
    document (--item) before a batch.

    It also runs while ingestion is paused: `zotrag pause`, restart the server
    with the new profile, then re-ingest, and the cancelled documents start
    over under the new settings instead of resuming under the old ones.
    """
    cfg = _cfg()
    state = State(cfg.state_file)
    client = Client(cfg)
    rows = syncmod.outdated(state, client)
    if item:
        rows = [row for row in rows if {row["attachment_key"], row["item_key"]} & set(item)]
    batch = rows[: limit if limit is not None else cfg.sync_limit]
    for row in batch:
        out.print(f"  {row['name']}", highlight=False)
    if not batch or not yes:
        rules = client.health()["configuration"]["parser_routing"]
        out.print(f"{len(rows)} processed or failed documents predate the server's parser rules ({escape(rules)}).")
        if batch:
            out.print(f"Re-run with --yes to delete and upload again the {len(batch)} listed.")
        return
    with out.status("Deleting them from LightRAG..."):
        result = syncmod.reingest(cfg, state, client, batch)
    for attachment in result.missing:
        out.print(f"  [yellow]no local file, left as it is[/yellow] {attachment.upload_name}", highlight=False)
    for attachment, reason in result.failed:
        out.print(f"  [red]failed[/red] {attachment.upload_name}: {reason}", highlight=False)
    out.print(
        f"{len(result.uploaded)} documents uploaded again, {len(rows) - len(result.uploaded)} left."
        " LightRAG is processing them: follow with `zotrag status`."
    )


@app.command()
def prune(yes: Annotated[bool, typer.Option("--yes", help="Actually delete.")] = False):
    """Remove from LightRAG the documents deleted from Zotero."""
    cfg = _cfg()
    state = State(cfg.state_file)
    client = Client(cfg)
    syncmod.refresh(state, client)
    gone = syncmod.removed_from_zotero(cfg, state)
    for row in gone:
        out.print(f"  {row['status']:<10} {row['name']}", highlight=False)
    if not gone or not yes:
        out.print(f"{len(gone)} documents no longer in Zotero." + (" Re-run with --yes to delete them." if gone else ""))
        return
    doc_ids = [row["doc_id"] for row in gone if row["doc_id"]]
    if doc_ids:
        out.print(client.delete_documents(doc_ids).get("message", ""))
    state.forget([row["attachment_key"] for row in gone])


@app.command()
def query(
    text: str,
    mode: Annotated[str, typer.Option(help="local | global | hybrid | naive | mix")] = "mix",
):
    """Ask the knowledge graph a question (quick check; use the WebUI or MCP for real work)."""
    answer = Client(_cfg()).query(text, mode)
    out.print(answer.get("response", ""), markup=False, highlight=False)


# ---------------------------------------------------------------- mcp


@mcp_app.command("serve")
def mcp_serve(
    write: Annotated[bool, typer.Option(help="Also expose endpoints that modify the graph and documents.")] = False,
    http: Annotated[Optional[int], typer.Option(help="Serve streamable HTTP on this port instead of stdio.")] = None,
):
    """Run the MCP server (stdio by default). Starts LightRAG if it is not running."""
    server = mcpmod.build_server(_cfg(), write=write)
    if http:
        server.run(transport="http", host="127.0.0.1", port=http, show_banner=False)
    else:
        server.run(show_banner=False)


@mcp_app.command("config")
def mcp_config(write: Annotated[bool, typer.Option()] = False):
    """Print the stdio launch configuration to paste into any MCP client."""
    import json

    spec = mcpmod.launch_spec(_cfg(), write)
    out.print_json(json.dumps({"mcpServers": {mcpmod.SERVER_NAME: spec}}))


@mcp_app.command("install")
def mcp_install(
    client: Annotated[str, typer.Option(help="claude-code | vscode | claude-desktop")] = "claude-code",
    scope: Annotated[str, typer.Option(help="claude-code only: project (.mcp.json) or user.")] = "project",
    directory: Annotated[Path, typer.Option("--dir", help="Project directory for project-scoped files.")] = Path("."),
    write: Annotated[bool, typer.Option(help="Register with write access to the graph.")] = False,
):
    """Register the MCP server with a client."""
    out.print(mcpmod.install(_cfg(), client, scope, directory.resolve(), write))
    if client == "claude-code":
        out.print(f"Also teach Claude how to use it: `zotrag mcp install-skill --scope {scope}`.")


@mcp_app.command("install-skill")
def mcp_install_skill(
    scope: Annotated[str, typer.Option(help="user (~/.claude/skills) or project (.claude/skills).")] = "user",
    directory: Annotated[Path, typer.Option("--dir", help="Project directory for --scope project.")] = Path("."),
    force: Annotated[bool, typer.Option(help="Replace a copy that differs (e.g. after upgrading).")] = False,
):
    """Install the zotero-lightrag Claude Code skill: how to query the graph well."""
    out.print(mcpmod.install_skill(scope, directory.resolve(), force))
