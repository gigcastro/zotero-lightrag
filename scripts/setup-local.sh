#!/usr/bin/env bash
# Serve LightRAG models locally with Ollama, so that document text does not
# leave the machine for the roles you choose. Combine with
# scripts/setup-mineru.sh for local PDF parsing.
set -euo pipefail

DEFAULT_LLM_MODEL="qwen3:30b"                  # ~19 GB; needs a 24 GB GPU
DEFAULT_EMBEDDING_MODEL="bge-m3:latest"        # these three must match
DEFAULT_EMBEDDING_DIM=1024                     # profiles/embedding/ollama.env
DEFAULT_EMBEDDING_CONTEXT=8192

usage() {
  cat <<USAGE
Usage: scripts/setup-local.sh [WHAT...] [OPTIONS]

What to set up (default: --llm --embedding, the fully local setup):
  --llm                    every LLM role on Ollama (selects the 'ollama' llm profile)
  --extraction             only entity/relation extraction on Ollama: the bulk of
                           the LLM calls. Keywords, answers and figure analysis
                           stay on the current llm profile (e.g. claude)
  --embedding              embeddings on Ollama (selects the 'ollama' embedding profile)

Options:
  --llm-model NAME         Ollama model for --llm / --extraction (default $DEFAULT_LLM_MODEL)
  --embedding-model NAME   Ollama embedding model (default $DEFAULT_EMBEDDING_MODEL); its
                           dimension and context length are read from Ollama
  --no-pull                do not pull the models (they are already there)
  -h, --help               this text

Environment: OLLAMA_HOST_URL (default http://localhost:11434), ZOTRAG (the
zotrag command), ZOTRAG_HOME (the instance).

Examples:
  scripts/setup-local.sh --embedding                        # bge-m3, keep the LLM as it is
  scripts/setup-local.sh --embedding --embedding-model qwen3-embedding:0.6b
  scripts/setup-local.sh --extraction --llm-model qwen3:14b # local extraction, hosted answers
  scripts/setup-local.sh                                    # everything local

To put extraction back on the llm profile:
  zotrag config set --unset EXTRACT_LLM_BINDING --unset EXTRACT_LLM_MODEL \\
    --unset EXTRACT_LLM_BINDING_HOST --unset EXTRACT_LLM_BINDING_API_KEY \\
    --unset EXTRACT_OLLAMA_LLM_NUM_CTX --unset EXTRACT_OLLAMA_LLM_THINK --unset EXTRACT_MAX_ASYNC_LLM
USAGE
}

die() { echo "setup-local.sh: $*" >&2; exit 2; }

DO_LLM=0 DO_EXTRACTION=0 DO_EMBEDDING=0 PULL=1
LLM_MODEL="${LLM_MODEL:-$DEFAULT_LLM_MODEL}"
EMBEDDING_MODEL="${EMBEDDING_MODEL:-$DEFAULT_EMBEDDING_MODEL}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --llm) DO_LLM=1 ;;
    --extraction) DO_EXTRACTION=1 ;;
    --embedding | --embeddings) DO_EMBEDDING=1 ;;
    --llm-model) [[ $# -ge 2 ]] || die "$1 needs a model name"; LLM_MODEL="$2"; shift ;;
    --llm-model=*) LLM_MODEL="${1#*=}" ;;
    --embedding-model) [[ $# -ge 2 ]] || die "$1 needs a model name"; EMBEDDING_MODEL="$2"; shift ;;
    --embedding-model=*) EMBEDDING_MODEL="${1#*=}" ;;
    --no-pull) PULL=0 ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "unknown argument '$1'" ;;
  esac
  shift
done
if (( !DO_LLM && !DO_EXTRACTION && !DO_EMBEDDING )); then DO_LLM=1 DO_EMBEDDING=1; fi
(( DO_LLM && DO_EXTRACTION )) && die "--llm already covers extraction: pass one of --llm and --extraction"
[[ -n "$LLM_MODEL" && -n "$EMBEDDING_MODEL" ]] || die "model names cannot be empty"

OLLAMA_HOST_URL="${OLLAMA_HOST_URL:-http://localhost:11434}"
ZOTRAG="${ZOTRAG:-$(dirname "$0")/../.venv/bin/zotrag}"
command -v "$ZOTRAG" >/dev/null 2>&1 || ZOTRAG=zotrag
command -v "$ZOTRAG" >/dev/null 2>&1 || die "zotrag not found: install the project first (see README)"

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
  for _ in $(seq 20); do
    curl -fsS "$OLLAMA_HOST_URL/api/version" >/dev/null 2>&1 && break
    sleep 1
  done
  curl -fsS "$OLLAMA_HOST_URL/api/version" >/dev/null 2>&1 || die "Ollama does not answer at $OLLAMA_HOST_URL (see /tmp/ollama-serve.log)"
fi

if (( PULL )); then
  if (( DO_LLM || DO_EXTRACTION )); then OLLAMA_HOST="$OLLAMA_HOST_URL" ollama pull "$LLM_MODEL"; fi
  if (( DO_EMBEDDING )); then OLLAMA_HOST="$OLLAMA_HOST_URL" ollama pull "$EMBEDDING_MODEL"; fi
fi

# Ask Ollama what the embedding model produces, instead of a table of models
# kept here: prints "<dimension> <context length>".
embedding_facts() {
  python3 - "$OLLAMA_HOST_URL" "$1" <<'PY'
import json, sys, urllib.request

host, model = sys.argv[1:3]


def post(path, body):
    request = urllib.request.Request(
        host + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


vectors = post("/api/embed", {"model": model, "input": "dimension probe"}).get("embeddings") or []
if not vectors or not vectors[0]:
    sys.exit(f"{model} returned no embedding: is it an embedding model?")
info = post("/api/show", {"model": model}).get("model_info") or {}
context = next((v for k, v in info.items() if k.endswith(".context_length") and isinstance(v, int)), 8192)
print(len(vectors[0]), context)
PY
}

# An instance to configure: create one with the default profiles if needed.
if ! "$ZOTRAG" config show >/dev/null 2>&1; then
  "$ZOTRAG" init
fi

EXTRACT_KEYS=(EXTRACT_LLM_BINDING EXTRACT_LLM_MODEL EXTRACT_LLM_BINDING_HOST EXTRACT_LLM_BINDING_API_KEY
  EXTRACT_OLLAMA_LLM_NUM_CTX EXTRACT_OLLAMA_LLM_THINK EXTRACT_MAX_ASYNC_LLM)
unset_args() { for key in "$@"; do printf -- '--unset\n%s\n' "$key"; done; }

if (( DO_LLM )); then
  "$ZOTRAG" config use --llm ollama >/dev/null
  # The profile is now the extraction model too: drop a previous --extraction.
  mapfile -t args < <(unset_args "${EXTRACT_KEYS[@]}")
  if [[ "$LLM_MODEL" == "$DEFAULT_LLM_MODEL" ]]; then
    args+=(--unset LLM_MODEL)
  else
    args+=("LLM_MODEL=$LLM_MODEL")
  fi
  "$ZOTRAG" config set "${args[@]}" >/dev/null
  [[ "$OLLAMA_HOST_URL" == "http://localhost:11434" ]] || "$ZOTRAG" config set "LLM_BINDING_HOST=$OLLAMA_HOST_URL" >/dev/null
  echo "LLM (all roles): ollama / $LLM_MODEL"
fi

if (( DO_EXTRACTION )); then
  # A role on another provider than the main LLM starts from empty provider
  # options, and LightRAG wants a key for it even though Ollama ignores it.
  "$ZOTRAG" config set \
    EXTRACT_LLM_BINDING=ollama \
    "EXTRACT_LLM_MODEL=$LLM_MODEL" \
    "EXTRACT_LLM_BINDING_HOST=$OLLAMA_HOST_URL" \
    EXTRACT_LLM_BINDING_API_KEY=ollama \
    EXTRACT_OLLAMA_LLM_NUM_CTX=32768 \
    EXTRACT_OLLAMA_LLM_THINK=false \
    EXTRACT_MAX_ASYNC_LLM=2 >/dev/null
  echo "Extraction: ollama / $LLM_MODEL (other roles stay on the llm profile)"
fi

if (( DO_EMBEDDING )); then
  read -r dim context < <(embedding_facts "$EMBEDDING_MODEL")
  limit=$(( context < 8192 ? context : 8192 ))
  "$ZOTRAG" config use --embedding ollama >/dev/null
  if [[ "$EMBEDDING_MODEL" == "$DEFAULT_EMBEDDING_MODEL" && "$dim" == "$DEFAULT_EMBEDDING_DIM" && "$limit" == "$DEFAULT_EMBEDDING_CONTEXT" ]]; then
    # The profile's own values: leave nothing behind from another model.
    "$ZOTRAG" config set --unset EMBEDDING_MODEL --unset EMBEDDING_DIM \
      --unset EMBEDDING_TOKEN_LIMIT --unset OLLAMA_EMBEDDING_NUM_CTX \
      --unset OLLAMA_EMBEDDING_NUM_BATCH >/dev/null
  else
    "$ZOTRAG" config set "EMBEDDING_MODEL=$EMBEDDING_MODEL" "EMBEDDING_DIM=$dim" \
      "EMBEDDING_TOKEN_LIMIT=$limit" "OLLAMA_EMBEDDING_NUM_CTX=$limit" \
      "OLLAMA_EMBEDDING_NUM_BATCH=$limit" >/dev/null
  fi
  [[ "$OLLAMA_HOST_URL" == "http://localhost:11434" ]] || "$ZOTRAG" config set "EMBEDDING_BINDING_HOST=$OLLAMA_HOST_URL" >/dev/null
  echo "Embeddings: ollama / $EMBEDDING_MODEL (dimension $dim, up to $limit tokens per chunk)"
fi

echo
# Says what is still missing, e.g. vectors made with another embedding model.
"$ZOTRAG" doctor || true
echo
echo "Apply with: zotrag server restart"
