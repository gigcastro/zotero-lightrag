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

INSTRUCTIONS = (
    "Knowledge graph built by LightRAG from the user's Zotero library (papers, books, "
    "reports). Use query_knowledge_graph for a cited answer, or retrieve_context to get "
    "the raw entities, relations and text chunks and reason over them yourself. Source "
    "file names end with the Zotero attachment key in parentheses."
)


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
        client=httpx2.AsyncClient(base_url=cfg.base_url, headers=headers, timeout=600),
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
