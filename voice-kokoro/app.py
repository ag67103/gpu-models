"""Text to speech, OpenAI style: POST /v1/audio/speech (JSON: model, input, voice, speed) -> a WAV.
Cortex asks for mp3 but accepts WAV too, so a WAV is always sent back. OpenAI voice names map to Kokoro voices.
STUB=1 skips the model (for tests)."""
import io
import os
import time
import wave
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

DIR = os.environ.get("KOKORO_DIR", "/kaggle/working/kokoro")
SERVED = "kokoro-82m"
STUB = os.environ.get("STUB") == "1"
VOICES = {"alloy": "af_alloy", "ash": "am_adam", "coral": "af_heart", "echo": "am_echo", "fable": "bm_fable", "nova": "af_nova",
          "onyx": "am_onyx", "sage": "af_sarah", "shimmer": "af_bella"}
DEFAULT_VOICE = "af_heart"
STATE: dict = {"k": None, "loaded_s": None}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not STUB:
        from kokoro_onnx import Kokoro
        t0 = time.time()
        STATE["k"] = Kokoro(f"{DIR}/kokoro-v1.0.onnx", f"{DIR}/voices-v1.0.bin")
        STATE["loaded_s"] = round(time.time() - t0, 1)
    yield


app = FastAPI(lifespan=lifespan)


class SpeechIn(BaseModel):
    model: str = SERVED
    input: str = Field(min_length=1, max_length=4000)
    voice: str = "alloy"
    speed: Optional[float] = 1.0
    response_format: Optional[str] = "wav"


def wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes()
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(pcm)
    return out.getvalue()


@app.get("/health")
def health():
    return {"ok": True, "model": SERVED, "loaded_s": STATE["loaded_s"]}


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": SERVED, "object": "model", "created": 0, "owned_by": "hexgrad"}]}


@app.post("/v1/audio/speech")
def speech(body: SpeechIn):
    voice = VOICES.get(body.voice, body.voice if "_" in body.voice else DEFAULT_VOICE)
    speed = min(2.0, max(0.5, body.speed or 1.0))
    if STUB:
        return Response(wav_bytes(np.zeros(2400, dtype=np.float32), 24000), media_type="audio/wav")
    try:
        samples, rate = STATE["k"].create(body.input, voice=voice, speed=speed, lang="en-us")
    except (ValueError, KeyError) as e:
        raise HTTPException(422, f"Kokoro couldn't say that: {e}")
    return Response(wav_bytes(samples, rate), media_type="audio/wav")
