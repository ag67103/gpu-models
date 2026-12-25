#!/usr/bin/env bash
set -e
command -v zstd >/dev/null || (apt-get update -qq && apt-get install -y -qq zstd)
command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
