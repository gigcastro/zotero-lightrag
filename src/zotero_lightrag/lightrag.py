"""The LightRAG server: process control and a thin REST client.

Everything substantial -- parsing, extraction, storage, the WebUI -- is the
stock ``lightrag-server`` (started through ``server.py``, which adds one
provider-compatibility fix). This module only starts/stops that process inside
an instance directory and calls its documented HTTP API.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from .config import Config

ACTIVE_STATUSES = ("pending", "parsing", "analyzing", "processing")


class LightRAGError(Exception):
    pass


# ------------------------------------------------------------- process


def server_binary() -> str:
    """``lightrag-server`` from the same environment as this package."""
    local = Path(sys.executable).parent / "lightrag-server"
    found = str(local) if local.exists() else shutil.which("lightrag-server")
    if not found:
        raise LightRAGError("lightrag-server not found. Install with: pip install 'lightrag-hku[api]'")
    return found


def server_pid(cfg: Config) -> int | None:
    """PID of this instance's server if the process exists, else None."""
    try:
        pid = int(cfg.pid_file.read_text().strip())
    except (FileNotFoundError, ValueError):
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        cfg.pid_file.unlink(missing_ok=True)
        return None
    except PermissionError:
        pass  # exists, owned by someone else
    return pid


def start_server(cfg: Config, wait: float = 120.0) -> int:
    if (pid := server_pid(cfg)) is not None:
        return pid
    missing = cfg.missing_required()
    if missing:
        raise LightRAGError(
            f"Missing settings for the selected profiles: {', '.join(missing)}. "
            f"Add them to [env] in {cfg.config_file} or to {cfg.secrets_file}."
        )
    cfg.render_env()
    env = cfg.lightrag_env()
    for key in ("INPUT_DIR", "WORKING_DIR"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    # `ant:` settings: fresh tokens through the process environment, which
    # LightRAG prefers over .env (load_dotenv(override=False)).
    credentials, expires = cfg.resolve_ant_credentials()
    with open(cfg.log_file, "ab") as log:
        # LightRAG reads .env from its working directory; the instance home is it.
        # Not the lightrag-server script itself: see server.py for what it adds.
        process = subprocess.Popen(
            [sys.executable, "-m", "zotero_lightrag.server"],
            cwd=cfg.home,
            env={**os.environ, **credentials},
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    cfg.pid_file.write_text(str(process.pid))
    if expires:
        cfg.token_expiry_file.write_text(str(int(expires)))
    else:
        cfg.token_expiry_file.unlink(missing_ok=True)
    client = Client(cfg)
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if process.poll() is not None:
            cfg.pid_file.unlink(missing_ok=True)
            raise LightRAGError(
                f"lightrag-server exited with code {process.returncode}. See {cfg.log_file}:\n{tail(cfg.log_file, 15)}"
            )
        if client.alive():
            return process.pid
        time.sleep(1)
    raise LightRAGError(f"lightrag-server did not answer within {wait:.0f}s. See {cfg.log_file}")


def stop_server(cfg: Config, wait: float = 60.0) -> bool:
    pid = server_pid(cfg)
    if pid is None:
        return False
    os.killpg(pid, signal.SIGTERM)
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if _gone(pid):
            break
        time.sleep(0.5)
    else:
        os.killpg(pid, signal.SIGKILL)
    cfg.pid_file.unlink(missing_ok=True)
    cfg.token_expiry_file.unlink(missing_ok=True)
    return True


# Renew this long before expiry: a document started just before the restart
# must still finish its LLM calls with the old token.
TOKEN_RENEW_MARGIN = 2 * 3600


def token_expires(cfg: Config) -> float | None:
    """Expiry of the `ant` access token the running server holds, if any."""
    try:
        return float(cfg.token_expiry_file.read_text().strip())
    except (FileNotFoundError, ValueError):
        return None


def renew_credentials(cfg: Config, client: "Client", margin: float = TOKEN_RENEW_MARGIN) -> bool:
    """Restart an idle server whose `ant` access token expires within ``margin``
    seconds, so it gets a fresh one. Returns True when it restarted.

    Only when nothing is being processed: a restart interrupts the pipeline.
    A token that expired mid-batch shows up as documents FAILED with HTTP 401,
    which `retry` and `watch` re-queue after this has renewed the token.
    """
    expires = token_expires(cfg)
    if expires is None or time.time() < expires - margin or server_pid(cfg) is None:
        return False
    if client.active_documents():
        return False
    # `ant` refreshes only near expiry; until it hands out a newer token a
    # restart would only reload the same one.
    _, fresh = cfg.resolve_ant_credentials()
    if fresh is not None and fresh <= expires and time.time() < expires:
        return False
    stop_server(cfg)
    start_server(cfg)
    return True


def _gone(pid: int) -> bool:
    try:
        finished, _ = os.waitpid(pid, os.WNOHANG)  # reap it if it is our child
        if finished:
            return True
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True


def tail(path: Path, lines: int = 40) -> str:
    if not path.is_file():
        return ""
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


# -------------------------------------------------------------- client


class Client:
    def __init__(self, cfg: Config, timeout: float = 60.0):
        headers = {"X-API-Key": cfg.api_key} if cfg.api_key else {}
        self.base_url = cfg.base_url
        self.http = httpx.Client(base_url=cfg.base_url, headers=headers, timeout=timeout)

    def _call(self, method: str, path: str, **kwargs):
        try:
            response = self.http.request(method, path, **kwargs)
        except httpx.TransportError as exc:
            raise LightRAGError(
                f"LightRAG server not reachable at {self.base_url} ({exc.__class__.__name__}). "
                "Start it with `zotrag server start`."
            ) from exc
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise LightRAGError(f"{method} {path} -> HTTP {response.status_code}: {detail}")
        return response.json()

    def alive(self) -> bool:
        try:
            return self.http.get("/health", timeout=5).status_code == 200
        except httpx.TransportError:
            return False

    def health(self) -> dict:
        return self._call("GET", "/health")

    def pipeline_status(self) -> dict:
        return self._call("GET", "/documents/pipeline_status")

    def status_counts(self) -> dict[str, int]:
        return self._call("GET", "/documents/status_counts").get("status_counts", {})

    def active_documents(self) -> int:
        counts = {k.lower(): v for k, v in self.status_counts().items()}
        return sum(counts.get(status, 0) for status in ACTIVE_STATUSES)

    def documents(self, statuses: list[str] | None = None) -> list[dict]:
        docs, page = [], 1
        while True:
            body = {"page": page, "page_size": 200, "sort_field": "updated_at", "sort_direction": "desc"}
            if statuses:
                body["status_filters"] = statuses
            data = self._call("POST", "/documents/paginated", json=body)
            docs += data["documents"]
            if not data["pagination"].get("has_next"):
                return docs
            page += 1

    def upload(self, path: Path, name: str, content_type: str) -> dict:
        with open(path, "rb") as handle:
            return self._call(
                "POST", "/documents/upload", files={"file": (name, handle, content_type)}, timeout=300
            )

    def cancel_pipeline(self) -> dict:
        return self._call("POST", "/documents/cancel_pipeline")

    def reprocess_failed(self) -> dict:
        return self._call("POST", "/documents/reprocess_failed")

    def delete_documents(self, doc_ids: list[str], delete_file: bool = True) -> dict:
        body = {"doc_ids": doc_ids, "delete_file": delete_file}
        return self._call("DELETE", "/documents/delete_document", json=body)

    def query(self, text: str, mode: str = "mix") -> dict:
        body = {"query": text, "mode": mode}
        return self._call("POST", "/query", json=body, timeout=600)
