"""Picture generation on a TPU, OpenAI style: POST /v1/images/generations (JSON: prompt, size, n) -> {"data": [{"b64_json": "<png>"}]}.
Stable Diffusion XL base 1.0 with diffusers' Flax pipeline (bf16, JAX): every chip makes one picture at once, so n up to the number of chips
costs the same as one. It is compiled once at start for 1024x1024 (the first compile takes minutes), and other sizes are resized.
STUB=1 skips the model (for tests off the TPU)."""
import base64
import io
import os
import threading
import time
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL = os.environ.get("MODEL", "stabilityai/stable-diffusion-xl-base-1.0")
REVISION = os.environ.get("REVISION", "refs/pr/95")  # the branch that has the Flax weights
STEPS = int(os.environ.get("STEPS", "25"))  # fixed: a different step count would compile again
SIDE = 1024
SERVED = "sdxl"
STUB = os.environ.get("STUB") == "1"
STATE: dict = {"pipe": None, "params": None, "n": 1, "lock": threading.Lock(), "loaded_s": None}


def run(prompt: str, seed: int):
    """One picture per chip, for the same prompt with different seeds. Returns a list of PIL images."""
    import jax
    import numpy as np
    from flax.training.common_utils import shard
    pipe, n = STATE["pipe"], STATE["n"]
    ids = shard(pipe.prepare_inputs([prompt] * n))
    neg = shard(pipe.prepare_inputs([""] * n))
    rng = jax.random.split(jax.random.PRNGKey(seed), n)
    out = pipe(ids, STATE["params"], rng, num_inference_steps=STEPS, neg_prompt_ids=neg, guidance_scale=5.0, height=SIDE, width=SIDE, jit=True).images
    arr = np.array(out).reshape((-1,) + out.shape[-3:])
    return pipe.numpy_to_pil(arr)


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not STUB:
        import jax
        import jax.numpy as jnp
        from diffusers import FlaxStableDiffusionXLPipeline
        from flax.jax_utils import replicate
        t0 = time.time()
        pipe, params = FlaxStableDiffusionXLPipeline.from_pretrained(MODEL, revision=REVISION, split_head_dim=True, dtype=jnp.bfloat16)
        params["scheduler"] = jax.tree_util.tree_map(lambda x: x.astype(jnp.float32), params["scheduler"])
        STATE.update(pipe=pipe, params=replicate(params), n=jax.device_count())
        run("warm up", 0)  # compiles for 1024x1024, so the first request is fast
        STATE["loaded_s"] = round(time.time() - t0, 1)
    yield


app = FastAPI(lifespan=lifespan)


class ImageIn(BaseModel):
    model: str = SERVED
    prompt: str = Field(min_length=1, max_length=2000)
    n: Optional[int] = 1
    size: Optional[str] = "1024x1024"
    response_format: Optional[str] = "b64_json"


def parse_size(s: Optional[str]) -> tuple[int, int]:
    try:
        w, h = (int(x) for x in (s or "1024x1024").lower().split("x"))
    except ValueError:
        raise HTTPException(422, "size must look like 1024x1024")
    return max(256, min(1024, w // 8 * 8)), max(256, min(1024, h // 8 * 8))


@app.get("/health")
def health():
    return {"ok": True, "model": SERVED, "loaded_s": STATE["loaded_s"], "chips": STATE["n"]}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": SERVED, "object": "model", "created": 0, "owned_by": "stabilityai"}]}


@app.get("/tpu")
def tpu():
    if STUB:
        return {"devices": ["stub"]}
    import jax
    return {"devices": [str(d) for d in jax.devices()], "jax": jax.__version__}


@app.post("/v1/images/generations")
def generate(body: ImageIn):
    w, h = parse_size(body.size)
    want = max(1, min(STATE["n"], body.n or 1))
    if STUB:
        from PIL import Image
        imgs = [Image.new("RGB", (SIDE, SIDE), (200, 120, 30))] * want
    else:
        with STATE["lock"]:  # one batch on the TPU at a time
            imgs = run(body.prompt, int(time.time()) % (2**31))[:want]
    out = []
    for img in imgs:
        if (w, h) != img.size:
            img = img.resize((w, h))
        buf = io.BytesIO(); img.save(buf, format="PNG")
        out.append({"b64_json": base64.b64encode(buf.getvalue()).decode()})
    return {"created": int(time.time()), "data": out}
