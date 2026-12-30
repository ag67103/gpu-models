#!/usr/bin/env bash
# TPU build: uses the JAX that the Kaggle TPU image already has; installs only what is missing. Prints what it found, for the deploy log.
set -e
python - <<'PY' || pip install -q --no-input "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
import jax; print("jax", jax.__version__, [d.platform for d in jax.devices()][:8])
PY
pip install -q --no-input fastapi "uvicorn[standard]" pillow numpy safetensors "diffusers==0.31.0" "transformers==4.44.2" flax
python -c "import jax; print('devices:', jax.device_count(), jax.devices()[0])"
