#!/usr/bin/env bash
# Linux (e.g. the lab RTX 4060 Ti):  scripts/start_server.sh /path/to/llama-server models/model.gguf
set -euo pipefail
SERVER=${1:?path to llama-server}; MODEL=${2:?path to .gguf}
PORT=${PORT:-8080}; CTX=${CTX:-16384}; PARALLEL=${PARALLEL:-1}; NGL=${NGL:-99}
mkdir -p slots
exec "$SERVER" -m "$MODEL" --host 127.0.0.1 --port "$PORT" -c $((CTX * PARALLEL)) -np "$PARALLEL" \
  -ngl "$NGL" --slot-save-path "$(realpath slots)" --no-webui
