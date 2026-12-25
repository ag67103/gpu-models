"""Speech to text, OpenAI style: POST /v1/audio/transcriptions (multipart: file, model) -> {"text": "..."}.
Cortex sends a 16 kHz mono 16-bit WAV. Runs openai/whisper-large-v3-turbo with transformers (fp16) on the GPU.
STUB=1 skips the model (for tests off the GPU)."""
import io
import os
import subprocess
import threading
import time
import wave
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

MODEL = os.environ.get("MODEL", "openai/whisper-large-v3-turbo")
SERVED = "whisper-large-v3-turbo"
STUB = os.environ.get("STUB") == "1"
MAX_BYTES = 8 * 1024 * 1024  # the GPU relay carries at most 8 MB a request
STATE: dict = {"pipe": None, "lock": threading.Lock(), "loaded_s": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not STUB:
        import torch
        from transformers import pipeline
        t0 = time.time()
        STATE["pipe"] = pipeline("automatic-speech-recognition", model=MODEL, torch_dtype=torch.float16, device="cuda:0")
        STATE["loaded_s"] = round(time.time() - t0, 1)
    yield


app = FastAPI(lifespan=lifespan)


def read_wav(b: bytes) -> np.ndarray:
    """16-bit PCM WAV -> mono float32 at 16 kHz."""
    try:
        with wave.open(io.BytesIO(b)) as w:
            ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(n)
    except wave.Error as e:
        raise HTTPException(422, f"Couldn't read the WAV file: {e}")
    if width != 2:
        raise HTTPException(422, "The WAV must be 16-bit.")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if rate != 16000 and len(x):
        x = np.interp(np.linspace(0, len(x) - 1, int(len(x) * 16000 / rate)), np.arange(len(x)), x).astype(np.float32)
    return x


@app.get("/health")
def health():
    return {"ok": True, "model": SERVED, "loaded_s": STATE["loaded_s"]}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": SERVED, "object": "model", "created": 0, "owned_by": "openai"}]}


@app.get("/gpu")
def gpu():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout
    return {"gpus": out.strip().splitlines()}


@app.post("/v1/audio/transcriptions")
def transcribe(file: UploadFile = File(...), model: str = Form(default=SERVED), language: str = Form(default=""), response_format: str = Form(default="json")):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "The recording is larger than 8 MB.")
    audio = read_wav(data)
    if not len(audio):
        raise HTTPException(422, "The recording is empty.")
    if STUB:
        return {"text": f"stub transcript of {len(audio) / 16000:.1f}s"}
    kw = {"generate_kwargs": {"language": language}} if language else {}
    with STATE["lock"]:  # one request on the GPU at a time
        out = STATE["pipe"]({"raw": audio, "sampling_rate": 16000}, chunk_length_s=30, batch_size=8, **kw)
    text = (out.get("text") or "").strip()
    return {"text": text} if response_format != "text" else text
