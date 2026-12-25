#!/usr/bin/env bash
# Starts Ollama on the port Thikana gives us, then downloads the model. Requests before the download ends return "model not found".
set -e
export OLLAMA_HOST="127.0.0.1:${PORT:?PORT is not set}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-/kaggle/working/ollama-models}"
export OLLAMA_KEEP_ALIVE=-1
MODEL="${MODEL:-qwen2.5vl:7b}"
ollama serve &
SERVER=$!
for i in $(seq 1 60); do curl -sf "http://${OLLAMA_HOST}/" >/dev/null && break; sleep 1; done
ollama pull "$MODEL"
echo "model ready: $MODEL"
wait $SERVER
