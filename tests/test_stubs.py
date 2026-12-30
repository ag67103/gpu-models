"""Plumbing tests with the models stubbed (STUB=1): request shapes, WAV handling, size limits. Run: STUB=1 python tests/test_stubs.py"""
import base64, importlib.util, io, os, sys, wave
os.environ["STUB"] = "1"
import numpy as np
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(folder):
    spec = importlib.util.spec_from_file_location(f"app_{folder}", f"{ROOT}/{folder}/app.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return TestClient(m.app)


def wav(rate=16000, secs=1.0, ch=1):
    x = (np.sin(np.linspace(0, 440 * 6.28 * secs, int(rate * secs))) * 12000).astype("<i2")
    if ch > 1: x = np.repeat(x[:, None], ch, axis=1).reshape(-1)
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(ch); w.setsampwidth(2); w.setframerate(rate); w.writeframes(x.tobytes())
    return b.getvalue()


with load("speech-whisper") as c:
    assert c.get("/health").json()["ok"]
    assert c.get("/v1/models").json()["data"][0]["id"] == "whisper-large-v3-turbo"
    r = c.post("/v1/audio/transcriptions", files={"file": ("recording.wav", wav(), "audio/wav")}, data={"model": "whisper-large-v3-turbo", "response_format": "json"})
    assert r.status_code == 200 and r.json()["text"].startswith("stub transcript of 1.0s"), r.text
    r = c.post("/v1/audio/transcriptions", files={"file": ("a.wav", wav(44100, 2.0, 2), "audio/wav")})
    assert r.json()["text"].startswith("stub transcript of 2.0s"), r.text   # stereo 44.1 kHz is mixed down and resampled
    assert c.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"not a wav", "audio/wav")}).status_code == 422
    assert c.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"\0" * (8 * 1024 * 1024 + 10), "audio/wav")}).status_code == 413
print("whisper ok")

with load("voice-kokoro") as c:
    assert c.get("/v1/models").json()["data"][0]["id"] == "kokoro-82m"
    r = c.post("/v1/audio/speech", json={"model": "kokoro-82m", "input": "Hello there", "voice": "alloy", "response_format": "mp3", "speed": 1.0})
    assert r.status_code == 200 and r.content[:4] == b"RIFF" and r.content[8:12] == b"WAVE", r.text[:100]
    assert c.post("/v1/audio/speech", json={"input": ""}).status_code == 422
print("kokoro ok")

with load("image-sdxl") as c:
    assert c.get("/v1/models").json()["data"][0]["id"] == "sdxl"
    r = c.post("/v1/images/generations", json={"model": "sdxl", "prompt": "a cat", "n": 1, "size": "1024x1024", "response_format": "b64_json"})
    png = base64.b64decode(r.json()["data"][0]["b64_json"])
    assert r.status_code == 200 and png.startswith(b"\x89PNG\r\n\x1a\n"), r.text[:100]
    assert c.post("/v1/images/generations", json={"prompt": "x", "size": "banana"}).status_code == 422
print("sdxl ok")

with load("image-sdxl-tpu") as c:
    r = c.post("/v1/images/generations", json={"model": "sdxl", "prompt": "a cat", "n": 1, "size": "512x512", "response_format": "b64_json"})
    png = base64.b64decode(r.json()["data"][0]["b64_json"])
    assert r.status_code == 200 and png.startswith(b"\x89PNG"), r.text[:100]
    assert c.post("/v1/images/generations", json={"prompt": "x", "size": "banana"}).status_code == 422
print("sdxl-tpu ok")
