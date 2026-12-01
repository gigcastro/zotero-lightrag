"""Instance layout and configuration.

An *instance* is one directory (the "home") holding everything for one
knowledge graph::

    config.toml     what the user edits: Zotero filters, profile names, overrides
    secrets.env     optional API keys (never rendered into config.toml)
    .env            GENERATED LightRAG server configuration
    inputs/         files handed to LightRAG        (LightRAG INPUT_DIR)
    rag_storage/    the knowledge graph             (LightRAG WORKING_DIR)
    state.sqlite    which Zotero attachments were sent to LightRAG
    server.pid / server.log

LightRAG itself is configured only through ``.env``. That file is assembled
from *profiles*: small ``.env`` fragments, one per concern (LLM provider,
embedding provider, parser, reranker), so switching provider is a one-word change.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import tomllib
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from dotenv import dotenv_values

PROFILE_KINDS = ("llm", "embedding", "parser", "rerank")
DEFAULT_PROFILES = {"llm": "gemini-vertex", "embedding": "gemini-vertex", "parser": "legacy", "rerank": "none"}

CONFIG_TEMPLATE = """\
# zotero-lightrag instance configuration.
# After editing run `zotrag config render` (server start does it for you).

[zotero]
data_dir = "{data_dir}"
# Libraries to read: "user", a group library name, or "*" for all of them.
libraries = ["user"]
# Restrict to these collections (sub-collections included). Empty = everything.
collections = []
content_types = ["application/pdf"]

[sync]
# Upper bound on documents uploaded by one `zotrag sync` run / watch cycle.
limit = 20
# Ignore attachments added to Zotero before this date (YYYY-MM-DD). Empty = no bound.
added_after = ""

[profiles]
# `zotrag config profiles` lists the available names.
llm = "{llm}"
embedding = "{embedding}"
parser = "{parser}"
rerank = "{rerank}"

[env]
# Any LightRAG server setting; these override the profiles.
# Gleaning (a second extraction pass per chunk) is on by default; MAX_GLEANING = "0"
# turns it off and roughly halves extraction cost, at the price of a sparser graph.
{env}
"""


def default_home() -> Path:
    if os.environ.get("ZOTRAG_HOME"):
        return Path(os.environ["ZOTRAG_HOME"]).expanduser()
    data = os.environ.get("XDG_DATA_HOME") or "~/.local/share"
    return Path(data).expanduser() / "zotero-lightrag"


def default_zotero_dir() -> Path:
    """Zotero's data directory: the profile's ``dataDir`` pref, else ~/Zotero."""
    for prefs in sorted(Path("~/.zotero/zotero").expanduser().glob("*/prefs.js")):
        match = re.search(
            r'user_pref\("extensions\.zotero\.dataDir",\s*"([^"]+)"\)', prefs.read_text(errors="ignore")
        )
        if match:
            return Path(match.group(1))
    return Path("~/Zotero").expanduser()


# --------------------------------------------------------------- profiles


def _profile_root():
    return resources.files("zotero_lightrag") / "profiles"


def prompt_dir() -> Path:
    """The packaged LightRAG prompt files (PROMPT_DIR): entity_type/*.yml."""
    return Path(str(resources.files("zotero_lightrag") / "prompts"))


def available_profiles(home: Path | None = None) -> dict[str, list[str]]:
    """Built-in profiles plus any ``<home>/profiles/<kind>/<name>.env``."""
    found: dict[str, list[str]] = {}
    for kind in PROFILE_KINDS:
        names = {p.name[:-4] for p in (_profile_root() / kind).iterdir() if p.name.endswith(".env")}
        if home and (home / "profiles" / kind).is_dir():
            names |= {p.stem for p in (home / "profiles" / kind).glob("*.env")}
        found[kind] = sorted(names)
    return found


def read_profile(kind: str | None, name: str, home: Path | None = None) -> str:
    """Text of a profile fragment; an instance-local file shadows a built-in one."""
    rel = f"{kind}/{name}.env" if kind else f"{name}.env"
    if home and (home / "profiles" / rel).is_file():
        return (home / "profiles" / rel).read_text()
    builtin = _profile_root() / rel
    if not builtin.is_file():
        choices = ", ".join(available_profiles(home).get(kind or "", []))
        raise ConfigError(f"Unknown {kind} profile '{name}'. Available: {choices}")
    return builtin.read_text()


def required_keys(text: str) -> list[str]:
    """Keys a profile declares with ``# required: A, B`` comment lines."""
    keys: list[str] = []
    for match in re.finditer(r"^#\s*required:\s*(.+)$", text, re.MULTILINE):
        keys += [k.strip() for k in match.group(1).split(",") if k.strip()]
    return keys


def _parse_env(text: str) -> dict[str, str]:
    values = dotenv_values(stream=io.StringIO(text), interpolate=False)
    return {k: v for k, v in values.items() if v is not None}


def _quote(value: str) -> str:
    if value and re.fullmatch(r"[A-Za-z0-9_./:@%+,=*-]+", value):
        return value
    if "'" not in value:
        return f"'{value}'"
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


class ConfigError(Exception):
    pass


# ------------------------------------------------------- ant credentials
#
# A setting whose value is ``ant:`` (or ``ant:<profile>``) is not a secret but
# a reference to a login of the Anthropic CLI (`ant auth login`). Its OAuth
# access token is short-lived (hours), so it is fetched when the server
# starts, handed to the server process through its environment (which wins
# over .env) and never written to disk.

ANT_PREFIX = "ant:"


def ant_access_token(profile: str = "") -> tuple[str, float | None]:
    """(access token, expiry as a Unix time or None) of an `ant` CLI login.

    ``ant auth print-credentials`` refreshes the token when it is expired or
    close to it, so the token returned is good for most of its lifetime.
    """
    ant = shutil.which("ant")
    if not ant:
        raise ConfigError("The `ant` CLI is not installed; it is needed for settings with the value `ant:`.")
    cmd = [ant, "auth", "print-credentials"] + (["--profile", profile] if profile else [])
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired as exc:
        raise ConfigError("`ant auth print-credentials` did not answer within 60s.") from exc
    try:
        data = json.loads(done.stdout) if done.returncode == 0 else {}
    except ValueError:
        data = {}
    token = data.get("access_token") or data.get("api_key")
    if not token:
        detail = done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "no credentials"
        raise ConfigError(
            f"No `ant` credentials for profile '{profile or 'active'}' ({detail}). Run `ant auth login`."
        )
    expires = data.get("expires_at")
    return token, float(expires) if expires else None


# ----------------------------------------------------------------- config


@dataclass
class Config:
    home: Path
    zotero_dir: Path
    libraries: list[str] = field(default_factory=lambda: ["user"])
    collections: list[str] = field(default_factory=list)
    content_types: list[str] = field(default_factory=lambda: ["application/pdf"])
    sync_limit: int = 20
    added_after: str = ""
    profiles: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_PROFILES))
    env: dict[str, str] = field(default_factory=dict)

    # -- paths
    @property
    def config_file(self) -> Path:
        return self.home / "config.toml"

    @property
    def env_file(self) -> Path:
        return self.home / ".env"

    @property
    def secrets_file(self) -> Path:
        return self.home / "secrets.env"

    @property
    def state_file(self) -> Path:
        return self.home / "state.sqlite"

    @property
    def pid_file(self) -> Path:
        return self.home / "server.pid"

    @property
    def log_file(self) -> Path:
        return self.home / "server.log"

    @property
    def pause_file(self) -> Path:
        return self.home / "paused"

    @property
    def token_expiry_file(self) -> Path:
        """When the `ant` access token the running server holds expires."""
        return self.home / "server.token-expires"

    # -- load
    @classmethod
    def load(cls, home: Path | None = None) -> "Config":
        home = (home or default_home()).expanduser().resolve()
        path = home / "config.toml"
        if not path.is_file():
            raise ConfigError(f"No instance at {home}. Run `zotrag init` first.")
        data = tomllib.loads(path.read_text())
        zotero, sync = data.get("zotero", {}), data.get("sync", {})
        return cls(
            home=home,
            zotero_dir=Path(zotero.get("data_dir") or default_zotero_dir()).expanduser(),
            libraries=list(zotero.get("libraries", ["user"])),
            collections=list(zotero.get("collections", [])),
            content_types=list(zotero.get("content_types", ["application/pdf"])),
            sync_limit=int(sync.get("limit", 20)),
            added_after=str(sync.get("added_after", "") or ""),
            profiles={**DEFAULT_PROFILES, **data.get("profiles", {})},
            env={k: str(v) for k, v in data.get("env", {}).items()},
        )

    # -- LightRAG environment
    def sources(self) -> list[tuple[str, dict[str, str]]]:
        """Ordered (label, values) layers; later layers override earlier ones."""
        layers = [("base", _parse_env(read_profile(None, "base", self.home)))]
        for kind in PROFILE_KINDS:
            name = self.profiles[kind]
            layers.append((f"{kind}: {name}", _parse_env(read_profile(kind, name, self.home))))
        if self.secrets_file.is_file():
            layers.append(("secrets.env", _parse_env(self.secrets_file.read_text())))
        layers.append(("config.toml [env]", dict(self.env)))
        return layers

    def lightrag_env(self) -> dict[str, str]:
        """The effective LightRAG settings, with instance directories pinned."""
        merged: dict[str, str] = {}
        for _, values in self.sources():
            merged.update(values)
        merged.setdefault("INPUT_DIR", str(self.home / "inputs"))
        merged.setdefault("WORKING_DIR", str(self.home / "rag_storage"))
        merged.setdefault("LOG_DIR", str(self.home))
        # Extraction prompt profiles (ENTITY_TYPE_PROMPT_FILE) ship with the
        # package; LightRAG resolves them under PROMPT_DIR/entity_type/.
        merged.setdefault("PROMPT_DIR", str(prompt_dir()))
        return merged

    def ant_references(self) -> dict[str, str]:
        """Settings that take their value from an `ant` login: key -> ant profile ('' = active)."""
        return {
            key: value[len(ANT_PREFIX) :].strip()
            for key, value in self.lightrag_env().items()
            if value.startswith(ANT_PREFIX)
        }

    def resolve_ant_credentials(self) -> tuple[dict[str, str], float | None]:
        """Fetch the `ant` tokens: (key -> token, earliest expiry or None)."""
        resolved: dict[str, str] = {}
        expiries: list[float] = []
        tokens: dict[str, tuple[str, float | None]] = {}
        for key, profile in self.ant_references().items():
            if profile not in tokens:
                tokens[profile] = ant_access_token(profile)
            resolved[key], expires = tokens[profile]
            if expires:
                expiries.append(expires)
        return resolved, min(expiries) if expiries else None

    def missing_required(self) -> list[str]:
        env = self.lightrag_env()
        missing = []
        for kind in PROFILE_KINDS:
            for key in required_keys(read_profile(kind, self.profiles[kind], self.home)):
                if not (env.get(key) or os.environ.get(key)) and key not in missing:
                    missing.append(key)
        return missing

    def render_env(self) -> Path:
        """Write the generated ``.env`` LightRAG reads at startup."""
        merged = self.lightrag_env()
        layers = self.sources()
        origin = {key: label for label, values in layers for key in values}
        lines = [
            "# GENERATED by `zotrag config render` -- do not edit.",
            "# Change config.toml ([profiles] / [env]) or secrets.env instead.",
        ]
        for label in [label for label, _ in layers] + ["instance"]:
            keys = [key for key in merged if origin.get(key, "instance") == label]
            if keys:
                lines += ["", f"### {label}"] + [f"{key}={_quote(merged[key])}" for key in keys]
        self.env_file.write_text("\n".join(lines) + "\n")
        self.env_file.chmod(0o600)
        return self.env_file

    # -- server address
    @property
    def base_url(self) -> str:
        env = self.lightrag_env()
        host = env.get("HOST", "127.0.0.1")
        if host in ("0.0.0.0", "::"):
            host = "127.0.0.1"
        scheme = "https" if env.get("SSL", "").lower() == "true" else "http"
        return f"{scheme}://{host}:{env.get('PORT', '9621')}"

    @property
    def api_key(self) -> str | None:
        return self.lightrag_env().get("LIGHTRAG_API_KEY") or None


def init_instance(
    home: Path,
    profiles: dict[str, str],
    env: dict[str, str],
    zotero_dir: Path | None = None,
    force: bool = False,
) -> Config:
    home = home.expanduser().resolve()
    profiles = {**DEFAULT_PROFILES, **profiles}
    path = home / "config.toml"
    if path.exists() and not force:
        raise ConfigError(f"{path} already exists (use --force to overwrite it).")
    for kind in PROFILE_KINDS:
        read_profile(kind, profiles[kind], home)  # validates the names
    home.mkdir(parents=True, exist_ok=True)
    env_lines = "\n".join(f'{k} = "{v}"' for k, v in env.items())
    path.write_text(
        CONFIG_TEMPLATE.format(data_dir=zotero_dir or default_zotero_dir(), env=env_lines, **profiles)
    )
    cfg = Config.load(home)
    cfg.render_env()
    return cfg


def set_zotero_dir(home: Path, zotero_dir: Path) -> None:
    """Rewrite ``[zotero] data_dir`` in config.toml, keeping the rest untouched."""
    path = home / "config.toml"
    line = f'data_dir = "{zotero_dir.expanduser().resolve()}"'
    text, count = re.subn(r'(?m)^data_dir\s*=\s*".*"$', lambda _: line, path.read_text(), count=1)
    if not count:
        raise ConfigError(f"No `data_dir = ...` line under [zotero] in {path}")
    path.write_text(text)


def set_env(cfg: Config, changes: dict[str, str | None]) -> None:
    """Set (or, with a None value, remove) keys of ``[env]`` in config.toml,
    keeping comments and the rest of the file untouched."""
    lines = cfg.config_file.read_text().splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == "[env]"), None)
    if start is None:
        lines += ["", "[env]"]
        start = len(lines) - 1
    end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
    for key, value in changes.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ConfigError(f"Not a setting name: '{key}'")
        pattern = re.compile(rf'^\s*"?{key}"?\s*=')
        found = next((i for i in range(start + 1, end) if pattern.match(lines[i])), None)
        if value is None:
            if found is not None:
                del lines[found]
                end -= 1
            cfg.env.pop(key, None)
            continue
        line = f"{key} = {json.dumps(value)}"  # a JSON string is a valid TOML basic string
        if found is not None:
            lines[found] = line
        else:
            pos = end
            while pos > start + 1 and not lines[pos - 1].strip():
                pos -= 1
            lines.insert(pos, line)
            end += 1
        cfg.env[key] = value
    text = "\n".join(lines) + "\n"
    tomllib.loads(text)  # never write an unreadable file
    cfg.config_file.write_text(text)


# ------------------------------------------------------ embedding baseline
#
# LightRAG records, per vector store, the embedding model and dimension it was
# first started with -- even while the store is still empty -- and refuses to
# start under another one until `lightrag-rebuild-vdb` has re-embedded it.

EMBEDDING_TARGETS = ("entities", "relationships", "chunks")


def embedding_baseline(cfg: Config) -> dict[str, tuple[str, int | None]]:
    """Recorded (model, dim) per vector store of the default workspace, if any."""
    path = Path(cfg.lightrag_env()["WORKING_DIR"]) / "kv_workspace_config.json"
    try:
        rows = json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {}
    found = {}
    for target in EMBEDDING_TARGETS:
        value = (rows.get(f"$default/embedding/{target}") or {}).get("value") or {}
        if value.get("model"):
            found[target] = (value["model"], value.get("dim"))
    return found


def embedding_mismatch(cfg: Config) -> str | None:
    """Why LightRAG would refuse to start with the configured embeddings, or None."""
    env = cfg.lightrag_env()
    model = env.get("EMBEDDING_MODEL", "")
    try:
        dim = int(env["EMBEDDING_DIM"]) if env.get("EMBEDDING_DIM") else None
    except ValueError:
        dim = None
    for target, (recorded_model, recorded_dim) in embedding_baseline(cfg).items():
        if recorded_model != model or (dim and recorded_dim and dim != recorded_dim):
            return (
                f"the graph's vectors ({target}) were made with {recorded_model} (dim {recorded_dim}), "
                f"the configuration says {model} (dim {dim})"
            )
    return None


def set_profiles(cfg: Config, changes: dict[str, str]) -> None:
    """Rewrite the profile names in config.toml, keeping the rest untouched."""
    text = cfg.config_file.read_text()
    for kind, name in changes.items():
        read_profile(kind, name, cfg.home)
        text, count = re.subn(rf'(?m)^{kind}\s*=\s*".*"$', f'{kind} = "{name}"', text, count=1)
        if not count:  # a kind added after this config.toml was written, e.g. rerank
            text, count = re.subn(r"(?m)^\[profiles\][^\n]*$", lambda m: f'{m.group(0)}\n{kind} = "{name}"', text, count=1)
        if not count:
            raise ConfigError(f"No [profiles] table in {cfg.config_file}")
        cfg.profiles[kind] = name
    cfg.config_file.write_text(text)
