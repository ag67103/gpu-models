#!/usr/bin/env bash
set -e
pip install -q --no-input fastapi "uvicorn[standard]" diffusers transformers accelerate safetensors pillow
