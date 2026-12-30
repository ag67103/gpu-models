# gpu-models

Code for the AI models that run on a Thikana GPU pool (Kaggle T4 sessions). It holds scripts only: no model weights and no secrets.
Weights are downloaded when a session starts. Put tokens in the service's secrets in Thikana, not here.

Each folder is one Thikana service. Add it with **Add service**, where it runs: the GPU pool, the same git address for all, and:

| Folder | Root directory | Build command | Start command | What it serves |
|---|---|---|---|---|
| `vision-qwen25vl` | `vision-qwen25vl` | `bash build.sh` | `bash start.sh` | `POST /v1/chat/completions` with pictures (Ollama, Qwen2.5-VL 7B) |
| `speech-whisper` | `speech-whisper` | `bash build.sh` | `bash start.sh` | `POST /v1/audio/transcriptions` (Whisper large-v3-turbo, GPU card 0) |
| `voice-kokoro` | `voice-kokoro` | `bash build.sh` | `bash start.sh` | `POST /v1/audio/speech` (Kokoro 82M, on the CPU) |
| `image-sdxl` | `image-sdxl` | `bash build.sh` | `bash start.sh` | `POST /v1/images/generations` (Stable Diffusion XL, GPU card 1) |
| `image-sdxl-tpu` | `image-sdxl-tpu` | `bash build.sh` | `bash start.sh` | Same route on a **TPU v5e-8** (JAX/Flax SDXL, one picture per chip). Untested on a real TPU yet. |

All of them also answer `GET /v1/models` and `GET /health` (the health path to set on the service); `speech-whisper` and `image-sdxl` have `GET /gpu` to read GPU memory.
Set the service's health path to `/health` for the three Python services, and `/` for the Ollama one.

Tests without a GPU: `STUB=1 python tests/test_stubs.py` (needs fastapi, httpx, numpy, pillow, python-multipart).

Licenses: Whisper is MIT, Kokoro is Apache-2.0, Stable Diffusion XL base is CreativeML OpenRAIL++-M, Qwen2.5-VL 7B is Apache-2.0. Check each before commercial use.

A session has 2 x 15 GB of GPU memory, about 21 GB of disk and no Docker, and services on one pool share the GPUs: keep the total in mind.
Each model's license applies to its weights; see the README in its folder.

`voice-kokoro` uses only the CPU, so it should run on a GPU session or a TPU session unchanged (set the service to run on either).
