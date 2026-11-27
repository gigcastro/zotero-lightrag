#!/usr/bin/env bash
# Prepare a purely local setup: LLM and embeddings served by Ollama, so no
# document text leaves the machine. Combine with scripts/setup-mineru.sh for
# local PDF parsing.
#
#   scripts/setup-local.sh            # pull the models, switch the instance
#   LLM_MODEL=qwen3:14b scripts/setup-local.sh
#
# Model names must match the `ollama` profiles, or override them in the
# [env] table of config.toml (LLM_MODEL, EMBEDDING_MODEL, EMBEDDING_DIM).
set -euo pipefail

LLM_MODEL="${LLM_MODEL:-qwen3:30b}"            # ~19 GB; needs a 24 GB GPU
EMBEDDING_MODEL="${EMBEDDING_MODEL:-bge-m3:latest}"
OLLAMA_HOST_URL="${OLLAMA_HOST_URL:-http://localhost:11434}"
ZOTRAG="${ZOTRAG:-$(dirname "$0")/../.venv/bin/zotrag}"
command -v "$ZOTRAG" >/dev/null 2>&1 || ZOTRAG=zotrag

if ! command -v ollama >/dev/null 2>&1; then
  cat >&2 <<'MSG'
Ollama is not installed. Install it first (asks for sudo), then re-run:

    curl -fsSL https://ollama.com/install.sh | sh
MSG
  exit 1
fi

if ! curl -fsS "$OLLAMA_HOST_URL/api/version" >/dev/null 2>&1; then
  echo "Starting ollama serve in the background..."
  nohup ollama serve >/tmp/ollama-serve.log 2>&1 &
  sleep 3
fi

ollama pull "$LLM_MODEL"
ollama pull "$EMBEDDING_MODEL"

if "$ZOTRAG" config show >/dev/null 2>&1; then
  "$ZOTRAG" config use --llm ollama --embedding ollama
else
  "$ZOTRAG" init --llm ollama --embedding ollama
fi

cat <<MSG

Local profiles selected (LLM $LLM_MODEL, embeddings $EMBEDDING_MODEL).
If you pulled non-default models, set LLM_MODEL / EMBEDDING_MODEL /
EMBEDDING_DIM under [env] in config.toml. Then:

    zotrag server restart
MSG
