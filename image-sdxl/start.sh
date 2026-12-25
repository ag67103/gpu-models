#!/usr/bin/env bash
# Stable Diffusion XL on the second GPU (card 1), served on $PORT. /health answers only once the model is loaded.
set -e
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export HF_HOME="${HF_HOME:-/kaggle/working/hf}"
exec python -m uvicorn app:app --host 127.0.0.1 --port "${PORT:?PORT is not set}" --log-level warning
