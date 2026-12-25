# gpu-models

Code for the AI models that run on a Thikana GPU pool (Kaggle T4 sessions). It holds scripts only: no model weights and no secrets.
Weights are downloaded when a session starts. Put tokens in the service's secrets in Thikana, not here.

Each folder is one Thikana service. Add it with **Add service**, where it runs: the GPU pool, the same git address for all, and:

| Folder | Root directory | Build command | Start command | What it serves |
|---|---|---|---|---|
| `vision-qwen25vl` | `vision-qwen25vl` | `bash build.sh` | `bash start.sh` | `POST /v1/chat/completions` with pictures (Ollama, Qwen2.5-VL 7B) |

A session has 2 x 15 GB of GPU memory, about 21 GB of disk and no Docker, and services on one pool share the GPUs: keep the total in mind.
Each model's license applies to its weights; see the README in its folder.
