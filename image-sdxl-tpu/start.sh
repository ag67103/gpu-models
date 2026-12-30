#!/usr/bin/env bash
# Stable Diffusion XL on the TPU (JAX/Flax), served on $PORT. /health answers only once the model is loaded and compiled.
set -e
export HF_HOME="${HF_HOME:-/kaggle/working/hf}"
exec python -m uvicorn app:app --host 127.0.0.1 --port "${PORT:?PORT is not set}" --log-level warning
