#!/usr/bin/env bash
# Kokoro 82M text to speech (ONNX, on the CPU: it is small and leaves the GPUs to the other models), served on $PORT.
set -e
DIR="${KOKORO_DIR:-/kaggle/working/kokoro}"
mkdir -p "$DIR"
REL=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
[ -s "$DIR/kokoro-v1.0.onnx" ] || curl -fL --retry 3 -o "$DIR/kokoro-v1.0.onnx" "$REL/kokoro-v1.0.onnx"
[ -s "$DIR/voices-v1.0.bin" ] || curl -fL --retry 3 -o "$DIR/voices-v1.0.bin" "$REL/voices-v1.0.bin"
export KOKORO_DIR="$DIR"
exec python -m uvicorn app:app --host 127.0.0.1 --port "${PORT:?PORT is not set}" --log-level warning
