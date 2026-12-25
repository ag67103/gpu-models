#!/usr/bin/env bash
# Whisper large-v3-turbo on the first GPU (card 0), served on $PORT. The service answers /health only once the model is loaded.
set -e
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-/kaggle/working/hf}"
exec python -m uvicorn app:app --host 127.0.0.1 --port "${PORT:?PORT is not set}" --log-level warning
