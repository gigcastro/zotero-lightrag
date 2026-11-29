"""Expose the LightRAG server to MCP clients (Claude Code, VS Code, ...).

LightRAG ships no MCP server, so the tools are *generated* from the running
server's own OpenAPI description by FastMCP: nothing of the API is re-coded
here, and the tools follow whatever LightRAG version is installed. This module
only chooses which endpoints to expose and writes client configuration.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import httpx

from .config import Config
from .lightrag import Client, LightRAGError, start_server

SERVER_NAME = "zotero-lightrag"

# (method, path, tool name): the read-only surface exposed by default.
READ_ROUTES = [
    ("POST", "/query", "query_knowledge_graph"),
    ("POST", "/query/data", "retrieve_context"),
    ("GET", "/graph/label/search", "search_entities"),
    ("GET", "/graph/label/popular", "popular_entities"),
    ("GET", "/graphs", "get_entity_subgraph"),
    ("GET", "/graph/entity/exists", "entity_exists"),
    ("POST", "/documents/paginated", "list_documents"),
    ("GET", "/documents/status_counts", "document_status_counts"),
    ("GET", "/documents/pipeline_status", "pipeline_status"),
]
# Never exposed, even with write access: auth, the Ollama emulation, streaming, docs.
NEVER = r"^/(login|auth|api/|health|docs|redoc|openapi|webui|workspace|query/stream|$)"

INSTRUCTIONS = """\
Knowledge graph built by LightRAG from the user's Zotero library (papers, books,
reports): entities and relations extracted from the documents, plus their text chunks.

Tools
- retrieve_context: retrieval only. Returns entities, relationships, text chunks and
  references as JSON for you to reason over and cite. Recommended.
- query_knowledge_graph: the same retrieval, then the server's own LLM writes a cited
  answer. Costs an LLM call on the server's account.
- search_entities, entity_exists, popular_entities, get_entity_subgraph: browse the graph
  by entity name. Names are exact, so search_entities first; the subgraph shows whether
  and how two concepts are connected.
- list_documents, document_status_counts, pipeline_status: what has been ingested.

Recommended call: retrieve_context with mode "mix", passing the keywords yourself:
- ll_keywords: specific things - names, acronyms, systems, methods, datasets
  (e.g. "MINS", "MSCKF", "time offset calibration").
- hl_keywords: themes and concepts (e.g. "multi-sensor fusion", "delayed measurements").
With either list given, the server skips its keyword-extraction LLM call: faster, free,
and it works even when the server's LLM is unavailable. Without them every query, on
both tools, needs that call.

Options (both query tools)
- mode: "mix" graph + text-chunk vectors (default); "local" entity-centred, for specific
  things; "global" relation-centred, for themes; "hybrid" local + global; "naive" plain
  vector search over chunks.
- top_k (entities/relations, default 40) and chunk_top_k (chunks, default 20): raise them
  for broad or survey questions.
- max_entity_tokens, max_relation_tokens, max_total_tokens: context budget.
- enable_rerank: reorder chunk candidates with the reranker, when one is configured (on by
  default then). Better chunks for a few seconds more per query; false for quick lookups.
- include_references, include_chunk_content (query_knowledge_graph): list the sources,
  with their text.

Reading results
- Source file names look like "<Authors> <Year> - <Title> (<KEY>).pdf". KEY is the Zotero
  attachment key: with the zotero-cli command, `zotero-cli read KEY --start-page N
  --end-page M` returns the paper's pages, to check a claim or quote it.
- The graph only knows the ingested documents. When retrieval comes back thin or from
  unrelated papers, say so instead of filling the gap; do not present a link between two
  concepts that the graph does not have.
- Errors carry their cause. When the server's LLM is unavailable (expired login,
  spending cap), retrieve_context with keywords still works.
"""

# ------------------------------------------------------ explained errors
#
# LightRAG answers a failed request with HTTP 500 and only an error id; the
# cause is in the server log. MCP clients see just the HTTP response, so the
# transport below looks the id up and puts the cause, and what to do about
# it, in the response.

_ERROR_ID = re.compile(r"error_id[\"'=:\s]+([0-9a-f]{6,})")
_LOG_TAIL = 4_000_000  # bytes of the log to search


def _log_cause(log_file: Path, error_id: str) -> str | None:
    """The server-log ERROR line that explains ``error_id``."""
    try:
        with open(log_file, "rb") as log:
            log.seek(max(0, log.seek(0, 2) - _LOG_TAIL))
            lines = log.read().decode(errors="replace").splitlines()
    except OSError:
        return None
    marker = f"error_id={error_id}"
    for i in range(len(lines) - 1, -1, -1):
        if marker in lines[i]:
            for line in reversed(lines[max(0, i - 400) : i]):
                if line.startswith("ERROR:"):
                    return line[len("ERROR:") :].strip()
            return None
    return None


def _advice(cause: str, path: str) -> str:
    low = cause.lower()
    if "401" in low or "authentication" in low or "access token" in low:
        advice = (
            "The server's LLM login was refused and could not be renewed: the user should run "
            "`ant auth login` (Anthropic) or fix the provider key; the server picks it up by itself."
        )
    elif any(s in low for s in ("usage limit", "spending", "quota", "credit", "billing", "insufficient")):
        advice = "The LLM provider account refused the call (spending cap, quota or credits); waiting will not help."
    elif "429" in low or "rate limit" in low or "overloaded" in low:
        advice = "The LLM provider is rate-limiting or overloaded; try again in a minute."
    else:
        return ""
    if path == "/query":
        advice += " Meanwhile, retrieve_context with hl_keywords and ll_keywords retrieves without the server's LLM."
    elif path == "/query/data":
        advice += " Pass hl_keywords and ll_keywords to retrieve without the server's LLM."
    return advice


def explain_error(body: str, log_file: Path, path: str = "") -> str | None:
    """A readable cause for a LightRAG error response, or None when there is nothing to add."""
    match = _ERROR_ID.search(body)
    cause = _log_cause(log_file, match.group(1)) if match else None
    if not cause:
        return None
    return " ".join(filter(None, [f"LightRAG error: {cause}", _advice(cause, path)]))


def _explaining_transport(httpx2, log_file: Path):
    class ExplainErrors(httpx2.AsyncBaseTransport):
        def __init__(self):
            self._inner = httpx2.AsyncHTTPTransport()

        async def handle_async_request(self, request):
            response = await self._inner.handle_async_request(request)
            if response.status_code < 500:
                return response
            body = await response.aread()
            await response.aclose()
            detail = explain_error(body.decode(errors="replace"), log_file, request.url.path)
            # The body is now decoded and possibly replaced: drop what described the old one.
            dropped = ("content-length", "content-encoding") + (("content-type",) if detail else ())
            headers = [(k, v) for k, v in response.headers.multi_items() if k.lower() not in dropped]
            if detail:
                body = json.dumps({"detail": detail}).encode()
                headers.append(("content-type", "application/json"))
            return httpx2.Response(response.status_code, headers=headers, content=body, request=request)

        async def aclose(self):
            await self._inner.aclose()

    return ExplainErrors()


def build_server(cfg: Config, write: bool = False, autostart: bool = True):
    import httpx2
    from fastmcp import FastMCP
    from fastmcp.server.providers.openapi import MCPType, RouteMap

    if autostart and not Client(cfg).alive():
        start_server(cfg)
    headers = {"X-API-Key": cfg.api_key} if cfg.api_key else {}
    try:
        response = httpx.get(f"{cfg.base_url}/openapi.json", headers=headers, timeout=30)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise LightRAGError(f"Cannot read {cfg.base_url}/openapi.json: {exc}") from exc
    spec = response.json()
    spec["servers"] = [{"url": cfg.base_url}]
    # The API key travels in the HTTP client's headers, never as a tool argument
    # (LightRAG's spec also lists it as an optional `api_key_header_value` param).
    for operations in spec.get("paths", {}).values():
        for operation in operations.values():
            if isinstance(operation, dict) and "parameters" in operation:
                operation["parameters"] = [
                    p
                    for p in operation["parameters"]
                    if p.get("in") != "header" and p.get("name") != "api_key_header_value"
                ]

    names = {}
    for method, path, name in READ_ROUTES:
        operation = spec.get("paths", {}).get(path, {}).get(method.lower(), {})
        if "operationId" in operation:
            names[operation["operationId"]] = name

    route_maps = [RouteMap(pattern=NEVER, mcp_type=MCPType.EXCLUDE)]
    if write:
        route_maps.append(RouteMap(mcp_type=MCPType.TOOL))
    else:
        route_maps += [
            RouteMap(methods=[method], pattern=f"^{re.escape(path)}$", mcp_type=MCPType.TOOL)
            for method, path, _ in READ_ROUTES
        ]
        route_maps.append(RouteMap(mcp_type=MCPType.EXCLUDE))

    return FastMCP.from_openapi(
        spec,
        client=httpx2.AsyncClient(
            base_url=cfg.base_url,
            headers=headers,
            timeout=600,
            transport=_explaining_transport(httpx2, cfg.log_file),
        ),
        name=SERVER_NAME,
        instructions=INSTRUCTIONS,
        route_maps=route_maps,
        mcp_names=names,
        validate_output=False,
    )


# ------------------------------------------------------- registration


def launch_spec(cfg: Config, write: bool = False) -> dict:
    """How an MCP client should start this server (stdio)."""
    zotrag = Path(sys.executable).parent / "zotrag"
    command = str(zotrag) if zotrag.exists() else (shutil.which("zotrag") or "zotrag")
    args = ["--home", str(cfg.home), "mcp", "serve"] + (["--write"] if write else [])
    return {"command": command, "args": args}


def _merge_json(path: Path, section: str, entry: dict) -> Path:
    data = json.loads(path.read_text()) if path.is_file() and path.read_text().strip() else {}
    data.setdefault(section, {})[SERVER_NAME] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")
    return path


def install(cfg: Config, client: str, scope: str, directory: Path, write: bool = False) -> str:
    """Register the server with an MCP client; returns a description of what was done."""
    spec = launch_spec(cfg, write)
    if client == "claude-code":
        if scope == "project":
            path = _merge_json(directory / ".mcp.json", "mcpServers", spec)
            return f"Wrote {path} (Claude Code asks to approve project servers on next start)."
        if not shutil.which("claude"):
            raise LightRAGError("`claude` CLI not found; use --scope project or `zotrag mcp config`.")
        subprocess.run(["claude", "mcp", "remove", "--scope", "user", SERVER_NAME], capture_output=True)
        done = subprocess.run(
            ["claude", "mcp", "add-json", "--scope", "user", SERVER_NAME, json.dumps(spec)],
            capture_output=True,
            text=True,
        )
        if done.returncode:
            raise LightRAGError(f"claude mcp add-json failed: {done.stderr.strip() or done.stdout.strip()}")
        return "Registered with Claude Code for all your projects (user scope)."
    if client == "vscode":
        path = _merge_json(directory / ".vscode" / "mcp.json", "servers", {"type": "stdio", **spec})
        return f"Wrote {path}."
    if client == "claude-desktop":
        path = Path("~/.config/Claude/claude_desktop_config.json").expanduser()
        return f"Wrote {_merge_json(path, 'mcpServers', spec)} (restart Claude Desktop)."
    raise LightRAGError(f"Unknown client '{client}'.")


# ------------------------------------------------------------- skill

SKILL_NAME = "zotero-lightrag"


def install_skill(scope: str, directory: Path, force: bool = False) -> str:
    """Copy the packaged Claude Code skill to ~/.claude/skills (user) or
    <directory>/.claude/skills (project). A copy that differs is kept unless ``force``."""
    from importlib import resources

    source = resources.files("zotero_lightrag") / "skills" / SKILL_NAME
    if scope == "user":
        target = Path("~/.claude/skills").expanduser() / SKILL_NAME
    elif scope == "project":
        target = directory / ".claude" / "skills" / SKILL_NAME
    else:
        raise LightRAGError(f"Unknown scope '{scope}' (user or project).")
    files = {entry.name: entry.read_bytes() for entry in source.iterdir() if entry.is_file()}
    differing = [name for name, data in files.items() if (target / name).is_file() and (target / name).read_bytes() != data]
    if differing and not force:
        raise LightRAGError(
            f"{target} already has a different {', '.join(differing)}: keeping it. Use --force to replace it."
        )
    if all((target / name).is_file() for name in files) and not differing:
        return f"Skill already up to date in {target}."
    target.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (target / name).write_bytes(data)
    return f"Installed the {SKILL_NAME} skill in {target} (Claude Code loads it on next start)."
