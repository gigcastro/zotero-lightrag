#!/usr/bin/env bash
# Install and run a local MinerU parsing service for LightRAG.
#
# LightRAG talks to MinerU over HTTP (MINERU_API_MODE=local). LightRAG 1.5.x
# uses the `mineru-api` task routes (POST /tasks) of the MinerU 3.x line;
# MinerU 4.x moved them to /v1/tasks, so this script pins <4.
#
#   scripts/setup-mineru.sh install     # create the venv and install MinerU
#   scripts/setup-mineru.sh start       # run mineru-api in the background
#   scripts/setup-mineru.sh stop|status|logs
#
# Then select the parser profile:  zotrag config use --parser mineru-local
set -euo pipefail

MINERU_HOME="${MINERU_HOME:-${XDG_DATA_HOME:-$HOME/.local/share}/zotero-lightrag-mineru}"
MINERU_SPEC="${MINERU_SPEC:-mineru[core]>=3,<4}"
MINERU_HOST="${MINERU_HOST:-127.0.0.1}"
MINERU_PORT="${MINERU_PORT:-8000}"
PYTHON="${PYTHON:-python3}"
VENV="$MINERU_HOME/venv"
PIDFILE="$MINERU_HOME/mineru-api.pid"
LOGFILE="$MINERU_HOME/mineru-api.log"

running() { [[ -f "$PIDFILE" ]] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

case "${1:-}" in
  install)
    mkdir -p "$MINERU_HOME"
    [[ -x "$VENV/bin/python" ]] || "$PYTHON" -m venv "$VENV"
    "$VENV/bin/pip" install --quiet --upgrade pip
    # `six` is imported by a MinerU 3.4 dependency but not declared by it.
    "$VENV/bin/pip" install --upgrade "$MINERU_SPEC" six
    echo "MinerU installed in $VENV. Model weights download on the first parse."
    ;;
  start)
    running && { echo "mineru-api already running (pid $(cat "$PIDFILE"))"; exit 0; }
    [[ -x "$VENV/bin/mineru-api" ]] || { echo "Run '$0 install' first." >&2; exit 1; }
    # mineru-api writes task results to ./output: keep them out of the caller's directory.
    cd "$MINERU_HOME"
    MINERU_MODEL_SOURCE="${MINERU_MODEL_SOURCE:-huggingface}" \
      nohup "$VENV/bin/mineru-api" --host "$MINERU_HOST" --port "$MINERU_PORT" \
      >"$LOGFILE" 2>&1 &
    echo $! >"$PIDFILE"
    echo "mineru-api starting on http://$MINERU_HOST:$MINERU_PORT (pid $!, log $LOGFILE)"
    ;;
  stop)
    if running; then kill "$(cat "$PIDFILE")" && echo "stopped"; else echo "not running"; fi
    rm -f "$PIDFILE"
    ;;
  status)
    if running; then
      echo "running (pid $(cat "$PIDFILE"))"
      curl -fsS "http://$MINERU_HOST:$MINERU_PORT/health" && echo
    else
      echo "not running"
    fi
    ;;
  logs) tail -n "${2:-50}" "$LOGFILE" ;;
  *) echo "usage: $0 install|start|stop|status|logs" >&2; exit 2 ;;
esac
