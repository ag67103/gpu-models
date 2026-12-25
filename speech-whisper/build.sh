#!/usr/bin/env bash
set -e
pip install -q --no-input fastapi "uvicorn[standard]" python-multipart transformers accelerate numpy
