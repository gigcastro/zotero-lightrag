"""``lightrag-server`` with one compatibility fix; zotrag starts this instead.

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

import functools
import logging
import sys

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


def main() -> None:
    # LightRAG imports the function from this module when it builds its LLM
    # roles, which happens inside main(), after this assignment.
    from lightrag.llm import openai as binding

    binding.openai_complete_if_cache = tolerate_json_object_rejection(binding.openai_complete_if_cache)

    from lightrag.api.lightrag_server import main as lightrag_main

    sys.exit(lightrag_main())


if __name__ == "__main__":
    main()
