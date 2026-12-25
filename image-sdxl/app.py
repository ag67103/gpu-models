"""Picture generation, OpenAI style: POST /v1/images/generations (JSON: prompt, size, n) -> {"data": [{"b64_json": "<png>"}]}.
Runs Stable Diffusion XL base 1.0 (fp16, with the fp16-safe VAE) with diffusers. One picture a request, sizes up to 1024.
STUB=1 skips the model (for tests)."""
import base64
import io
import os
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL = os.environ.get("MODEL", "stabilityai/stable-diffusion-xl-base-1.0")
VAE = os.environ.get("VAE", "madebyollin/sdxl-vae-fp16-fix")
STEPS = int(os.environ.get("STEPS", "25"))
SERVED = "sdxl"
STUB = os.environ.get("STUB") == "1"
STATE: dict = {"pipe": None, "lock": threading.Lock(), "loaded_s": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not STUB:
        import torch
        from diffusers import AutoencoderKL, StableDiffusionXLPipeline
        t0 = time.time()
        vae = AutoencoderKL.from_pretrained(VAE, torch_dtype=torch.float16)
        pipe = StableDiffusionXLPipeline.from_pretrained(MODEL, vae=vae, torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
        STATE["pipe"] = pipe.to("cuda:0")
        STATE["loaded_s"] = round(time.time() - t0, 1)
    yield


app = FastAPI(lifespan=lifespan)


class ImageIn(BaseModel):
    model: str = SERVED
    prompt: str = Field(min_length=1, max_length=2000)
    n: Optional[int] = 1
    size: Optional[str] = "1024x1024"
    response_format: Optional[str] = "b64_json"
    steps: Optional[int] = None


def parse_size(s: Optional[str]) -> tuple[int, int]:
    try:
        w, h = (int(x) for x in (s or "1024x1024").lower().split("x"))
    except ValueError:
        raise HTTPException(422, "size must look like 1024x1024")
    return max(256, min(1024, w // 8 * 8)), max(256, min(1024, h // 8 * 8))


@app.get("/health")
def health():
    return {"ok": True, "model": SERVED, "loaded_s": STATE["loaded_s"]}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": SERVED, "object": "model", "created": 0, "owned_by": "stabilityai"}]}


@app.get("/gpu")
def gpu():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return {"gpus": out.strip().splitlines()}


@app.post("/v1/images/generations")
def generate(body: ImageIn):
    w, h = parse_size(body.size)
    if STUB:
        from PIL import Image
        img = Image.new("RGB", (w, h), (30, 120, 200))
    else:
        with STATE["lock"]:  # one picture on the GPU at a time
            img = STATE["pipe"](prompt=body.prompt, width=w, height=h, num_inference_steps=min(50, max(1, body.steps or STEPS))).images[0]
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return {"created": int(time.time()), "data": [{"b64_json": base64.b64encode(buf.getvalue()).decode()}]}
