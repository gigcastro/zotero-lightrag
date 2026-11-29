"""``lightrag-server`` with two additions; zotrag starts this instead.

1. Anthropic access tokens renewed in place (``AntTokens``, below).
2. A compatibility fix for endpoints that reject ``json_object``:

LightRAG's figure, table and equation analysis always asks the model for
``response_format={"type": "json_object"}`` (``lightrag/pipeline.py``; there is
no setting for it). Some OpenAI-compatible endpoints accept only
``json_schema`` -- Anthropic's answers HTTP 400 ``response_format.type: Input
should be 'json_schema'`` -- so under them every document with a figure, table
or equation ends up FAILED.

The analysis prompts already ask for JSON, and LightRAG parses the answer
tolerantly and retries once when it does not conform, so the constraint is
not needed. The wrapper below repeats a call that was rejected for its
``response_format`` without it, and stops sending it to that host. Hosts that
accept ``json_object`` are unaffected.

Run as ``python -m zotero_lightrag.server`` in the instance directory.
"""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import os
import sys
import threading
import time
from pathlib import Path

log = logging.getLogger("lightrag")

# Base URLs that rejected response_format=json_object, for this process.
_refused: set[str] = set()


def _wants_json_object(kwargs: dict) -> bool:
    fmt = kwargs.get("response_format")
    return isinstance(fmt, dict) and fmt.get("type") == "json_object"


def _response_format_rejected(error: BaseException) -> bool:
    return getattr(error, "status_code", None) == 400 and "response_format" in str(error)


def tolerate_json_object_rejection(complete):
    """Wrap LightRAG's ``openai_complete_if_cache`` as described above."""

    @functools.wraps(complete)
    async def wrapper(*args, **kwargs):
        if not _wants_json_object(kwargs):
            return await complete(*args, **kwargs)
        host = kwargs.get("base_url") or ""
        if host not in _refused:
            try:
                return await complete(*args, **kwargs)
            except Exception as error:
                if not _response_format_rejected(error):
                    raise
                if host not in _refused:
                    _refused.add(host)
                    log.warning(
                        f"{host or 'LLM endpoint'} rejects response_format=json_object ({error}); "
                        "sending these requests without it from now on."
                    )
        kwargs.pop("response_format")
        return await complete(*args, **kwargs)

    return wrapper


# ------------------------------------------------------ ant token renewal
#
# Settings whose value is `ant:` take a short-lived OAuth access token from the
# Anthropic CLI login (config.py). zotrag passes the tokens to this process in
# its environment, with ZOTRAG_ANT_REFS (setting -> ant profile). LightRAG
# hands every LLM call its role's api_key, so a call carrying one of those
# tokens gets the current one instead: `ant auth print-credentials` (which uses
# the login's refresh token) is asked for a new one shortly before expiry, or
# after an HTTP 401. The server never has to restart for a new token, whoever
# uses it: MCP clients, the WebUI or `zotrag sync`.

RENEW_MARGIN = 15 * 60  # renew this long before the token expires
RETRY_AFTER = 60  # after a failed or fruitless renewal, wait this long before asking again


class AntTokens:
    def __init__(
        self,
        refs: dict[str, str],
        tokens: dict[str, str],
        expires: float | None,
        expiry_file: Path | None = None,
        fetch=None,
    ):
        if fetch is None:
            from .config import ant_access_token as fetch
        self._fetch = fetch
        self._expiry_file = expiry_file
        self._lock = threading.Lock()  # renewals run in worker threads (asyncio.to_thread)
        self._current: dict[str, tuple[str, float | None]] = {}  # ant profile -> (token, expiry)
        self._profile_of: dict[str, str] = {}  # every token handed out -> its ant profile
        self._next_try: dict[str, float] = {}
        for key, profile in refs.items():
            if tokens.get(key):
                self._current[profile] = (tokens[key], expires)
                self._profile_of[tokens[key]] = profile

    @classmethod
    def from_env(cls, environ=os.environ) -> "AntTokens | None":
        refs = json.loads(environ.get("ZOTRAG_ANT_REFS") or "{}")
        if not refs:
            return None
        expires = environ.get("ZOTRAG_ANT_EXPIRES")
        expiry_file = environ.get("ZOTRAG_TOKEN_EXPIRY_FILE")
        return cls(
            refs,
            {key: environ.get(key, "") for key in refs},
            float(expires) if expires else None,
            Path(expiry_file) if expiry_file else None,
        )

    def profile(self, api_key) -> str | None:
        """The ant profile a token came from; None for any other key."""
        return self._profile_of.get(api_key) if isinstance(api_key, str) else None

    async def token(self, profile: str, force: bool = False) -> str:
        """The token to use now for ``profile``; renewed first when due (or forced)."""
        token, expires = self._current[profile]
        now = time.time()
        due = force or (expires is not None and now >= expires - RENEW_MARGIN)
        if not due or now < self._next_try.get(profile, 0):
            return token
        return await asyncio.to_thread(self._renew, profile, token)

    def _renew(self, profile: str, stale: str) -> str:
        with self._lock:
            token, _ = self._current[profile]
            if token != stale:  # another call renewed it meanwhile
                return token
            try:
                fresh, expires = self._fetch(profile)
            except Exception as exc:  # ConfigError: no login, `ant` missing or hanging
                self._next_try[profile] = time.time() + RETRY_AFTER
                log.error(
                    f"Could not renew the Anthropic access token from the `ant` login: {exc} "
                    "Run `ant auth login`; the server picks the new login up by itself."
                )
                return token
            if fresh == token:  # `ant` refreshes only near expiry: nothing newer yet
                self._next_try[profile] = time.time() + RETRY_AFTER
                return token
            self._current[profile] = (fresh, expires)
            self._profile_of[fresh] = profile
            self._next_try.pop(profile, None)
            self._write_expiry()
            until = time.strftime(" (valid until %H:%M)", time.localtime(expires)) if expires else ""
            log.info(f"Renewed the Anthropic access token from the `ant` login{until}.")
            return fresh

    def _write_expiry(self) -> None:
        # Only informational: what `zotrag status` and `doctor` show.
        expiries = [e for _, e in self._current.values() if e]
        if not (self._expiry_file and expiries):
            return
        try:
            self._expiry_file.write_text(str(int(min(expiries))))
        except OSError as exc:
            log.warning(f"Could not record the token expiry in {self._expiry_file}: {exc}")


def renew_ant_tokens(complete, tokens: AntTokens):
    """Wrap LightRAG's ``openai_complete_if_cache`` as described above."""

    @functools.wraps(complete)
    async def wrapper(*args, **kwargs):
        profile = tokens.profile(kwargs.get("api_key"))
        if profile is None:
            return await complete(*args, **kwargs)
        kwargs["api_key"] = await tokens.token(profile)
        try:
            return await complete(*args, **kwargs)
        except Exception as error:
            if getattr(error, "status_code", None) != 401:
                raise
            fresh = await tokens.token(profile, force=True)
            if fresh == kwargs["api_key"]:
                raise
            kwargs["api_key"] = fresh
            return await complete(*args, **kwargs)

    return wrapper


def main() -> None:
    # LightRAG imports the function from this module when it builds its LLM
    # roles, which happens inside main(), after this assignment.
    from lightrag.llm import openai as binding

    complete = tolerate_json_object_rejection(binding.openai_complete_if_cache)
    if tokens := AntTokens.from_env():
        complete = renew_ant_tokens(complete, tokens)
    binding.openai_complete_if_cache = complete

    from lightrag.api.lightrag_server import main as lightrag_main

    sys.exit(lightrag_main())


if __name__ == "__main__":
    main()
