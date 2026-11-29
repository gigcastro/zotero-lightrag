#!/usr/bin/env bash
# Install and run a local reranker for LightRAG: bge-reranker-v2-m3 (GGUF)
# served by llama.cpp's llama-server. Its /v1/rerank endpoint speaks the
# Cohere/Jina rerank API that LightRAG's `cohere` binding uses, so nothing is
# re-implemented here. (Ollama has no rerank API.)
#
#   scripts/setup-reranker.sh install     # download llama.cpp and the model
#   scripts/setup-reranker.sh start       # run llama-server in the background
#   scripts/setup-reranker.sh check       # rerank two sentences, to see it work
#   scripts/setup-reranker.sh stop|status|logs
#
# Then select the reranker profile:
#   zotrag config use --rerank llama-cpp && zotrag server restart
# and back to none with `zotrag config use --rerank none`.
set -euo pipefail

RERANKER_HOME="${RERANKER_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/zotero-lightrag-reranker}"
# A pinned llama.cpp release (https://github.com/ggml-org/llama.cpp/releases).
# Prebuilt Linux x64 variants used here: vulkan (any GPU with a Vulkan driver,
# NVIDIA included; no CUDA toolkit needed) and cpu.
LLAMA_CPP_BUILD="${LLAMA_CPP_BUILD:-b12400}"
LLAMA_CPP_VARIANT="${LLAMA_CPP_VARIANT:-auto}" # auto | vulkan | cpu
# Or a llama-server you already have (Homebrew on macOS, your own CUDA build):
# `install` then only fetches the model.
LLAMA_SERVER="${LLAMA_SERVER:-}"
MODEL_URL="${RERANKER_MODEL_URL:-https://huggingface.co/gpustack/bge-reranker-v2-m3-GGUF/resolve/main/bge-reranker-v2-m3-Q8_0.gguf}"
RERANKER_HOST="${RERANKER_HOST:-127.0.0.1}"
RERANKER_PORT="${RERANKER_PORT:-8012}" # profiles/rerank/llama-cpp.env expects 8012
# Tokens per query+chunk pair (LightRAG chunks are ~1200 tokens) and pairs
# scored at once. bge-reranker-v2-m3 accepts up to 8192.
SLOT_CONTEXT="${RERANKER_SLOT_CONTEXT:-4096}"
PARALLEL="${RERANKER_PARALLEL:-4}"

MODEL="$RERANKER_HOME/models/$(basename "$MODEL_URL")"
SERVER_PATH_FILE="$RERANKER_HOME/llama-server.path"
PIDFILE="$RERANKER_HOME/llama-server.pid"
LOGFILE="$RERANKER_HOME/llama-server.log"
URL="http://$RERANKER_HOST:$RERANKER_PORT"

die() { echo "setup-reranker.sh: $*" >&2; exit 1; }
running() { [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }
healthy() { curl -fsS "$URL/health" >/dev/null 2>&1; }

server_binary() {
  if [[ -n "$LLAMA_SERVER" ]]; then echo "$LLAMA_SERVER"
  elif [[ -f "$SERVER_PATH_FILE" ]]; then cat "$SERVER_PATH_FILE"
  else return 1
  fi
}

download() { # url destination
  mkdir -p "$(dirname "$2")"
  curl -fL --retry 3 --progress-bar -o "$2.part" "$1"
  mv "$2.part" "$2"
}

install_llama_cpp() {
  if [[ -n "$LLAMA_SERVER" ]]; then
    [[ -x "$LLAMA_SERVER" ]] || die "LLAMA_SERVER=$LLAMA_SERVER is not an executable"
    echo "$LLAMA_SERVER" >"$SERVER_PATH_FILE"
    echo "Using $LLAMA_SERVER"
    return
  fi
  [[ "$(uname -s)-$(uname -m)" == "Linux-x86_64" ]] ||
    die "no prebuilt llama.cpp here for $(uname -s)-$(uname -m): install it (e.g. \`brew install llama.cpp\`) and re-run with LLAMA_SERVER=\$(command -v llama-server)"
  local variant="$LLAMA_CPP_VARIANT" asset dest
  if [[ "$variant" == auto ]]; then
    # Not `grep -q`: it exits at the first match, ldconfig dies of SIGPIPE and,
    # under pipefail, the test fails.
    if command -v nvidia-smi >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep 'libvulkan\.so\.1' >/dev/null; then
      variant=vulkan
    else
      variant=cpu  # AMD/Intel GPUs: LLAMA_CPP_VARIANT=vulkan
    fi
  fi
  case "$variant" in
    vulkan) asset="llama-$LLAMA_CPP_BUILD-bin-ubuntu-vulkan-x64.tar.gz" ;;
    cpu) asset="llama-$LLAMA_CPP_BUILD-bin-ubuntu-x64.tar.gz" ;;
    *) die "LLAMA_CPP_VARIANT must be auto, vulkan or cpu (got '$variant')" ;;
  esac
  dest="$RERANKER_HOME/llama.cpp/$LLAMA_CPP_BUILD-$variant"
  if [[ ! -x "$dest/llama-server" ]]; then
    echo "Downloading llama.cpp $LLAMA_CPP_BUILD ($variant)..."
    download "https://github.com/ggml-org/llama.cpp/releases/download/$LLAMA_CPP_BUILD/$asset" "$RERANKER_HOME/$asset"
    mkdir -p "$dest"
    tar -xzf "$RERANKER_HOME/$asset" -C "$dest" --strip-components=1
    rm -f "$RERANKER_HOME/$asset"
  fi
  [[ -x "$dest/llama-server" ]] || die "no llama-server in $asset"
  echo "$dest/llama-server" >"$SERVER_PATH_FILE"
  echo "llama.cpp $LLAMA_CPP_BUILD ($variant) in $dest"
  if [[ "$variant" == cpu ]]; then
    echo "Warning: on a CPU, reranking the ~150 chunk candidates of a query takes longer than"
    echo "LightRAG's 60 s limit, so it falls back to the unreranked order. Use a GPU build."
  fi
}

case "${1:-}" in
  install)
    mkdir -p "$RERANKER_HOME"
    install_llama_cpp
    if [[ ! -f "$MODEL" ]]; then
      echo "Downloading $(basename "$MODEL") (~600 MB)..."
      download "$MODEL_URL" "$MODEL"
    fi
    echo "Model: $MODEL"
    echo "Next: $0 start"
    ;;
  start)
    running && { echo "llama-server already running (pid $(cat "$PIDFILE")) on $URL"; exit 0; }
    server="$(server_binary)" || die "run '$0 install' first"
    [[ -f "$MODEL" ]] || die "no model at $MODEL: run '$0 install' first"
    # -ngl 99: every layer on the GPU (ignored by the cpu build). A pair must fit
    # one micro-batch, hence -b/-ub = the per-slot context.
    nohup "$server" -m "$MODEL" --reranking --host "$RERANKER_HOST" --port "$RERANKER_PORT" \
      -c $((SLOT_CONTEXT * PARALLEL)) -np "$PARALLEL" -b "$SLOT_CONTEXT" -ub "$SLOT_CONTEXT" -ngl 99 \
      >"$LOGFILE" 2>&1 &
    echo $! >"$PIDFILE"
    for _ in $(seq 60); do
      healthy && break
      running || die "llama-server exited; see $LOGFILE:"$'\n'"$(tail -n 15 "$LOGFILE")"
      sleep 1
    done
    healthy || die "llama-server does not answer at $URL/health yet; see $LOGFILE"
    echo "Reranker running on $URL (pid $(cat "$PIDFILE"), log $LOGFILE)"
    if [[ "$URL" != "http://127.0.0.1:8012" ]]; then
      echo "Not the profile's address: zotrag config set RERANK_BINDING_HOST=$URL/v1/rerank"
    fi
    ;;
  check)
    healthy || die "not answering at $URL (run '$0 start')"
    # Expect the first document to score clearly higher than the second.
    curl -fsS "$URL/v1/rerank" -H 'Content-Type: application/json' -d '{
      "model": "bge-reranker-v2-m3",
      "query": "How does the filter handle delayed sensor measurements?",
      "documents": ["Measurements that arrive late are fused by interpolating between cloned IMU poses.",
                    "The dataset was recorded in a forest during summer."]}'
    echo
    ;;
  stop)
    if running; then kill "$(cat "$PIDFILE")" && echo "stopped"; else echo "not running"; fi
    rm -f "$PIDFILE"
    ;;
  status)
    if running; then
      echo "running (pid $(cat "$PIDFILE")) on $URL"
      healthy && echo "healthy" || echo "not healthy yet (loading?)"
    else
      echo "not running"
    fi
    ;;
  logs) tail -n "${2:-50}" "$LOGFILE" ;;
  *) echo "usage: $0 install|start|check|stop|status|logs" >&2; exit 2 ;;
esac
