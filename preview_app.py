"""Isolated, access-code protected narration trial. Not the production application."""
import io
import json
import os
import secrets
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from story_speech import SpeechConfig, StorySpeech

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


class ExistingJoanna:
    def synthesize_speech(self, Text, **kwargs):
        request = urllib.request.Request(
            "https://storytelling-backend-i2pl.onrender.com/tts",
            data=json.dumps({"text": Text}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=45) as response:
            if response.status != 200 or "audio/" not in response.headers.get("Content-Type", ""):
                raise RuntimeError("Joanna sample unavailable")
            audio = response.read(32 * 1024 * 1024 + 1)
        if len(audio) > 32 * 1024 * 1024:
            raise RuntimeError("Audio too large")
        return {"AudioStream": io.BytesIO(audio)}


polly = ExistingJoanna()
fish = StorySpeech(polly, SpeechConfig(provider="fish", api_key=os.getenv("FISH_API_KEY", "")))
joanna = StorySpeech(polly, SpeechConfig())
calls = deque()
rate_lock = threading.Lock()


class PreviewRequest(BaseModel):
    text: str = Field(min_length=1, max_length=12000)
    voice: str = "british"


@app.get("/health")
def health():
    return {"status": "ok", "preview": True}


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(Path(__file__).with_name("voice_preview.html").read_text(), headers={
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        "Referrer-Policy": "no-referrer", "X-Frame-Options": "DENY",
        "Content-Security-Policy": "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src 'self' blob:; connect-src 'self'; frame-ancestors 'none'",
    })


@app.post("/api/preview")
async def preview(body: PreviewRequest, x_preview_access: str = Header(default="")):
    expected = os.getenv("PREVIEW_ACCESS_CODE", "")
    if not expected or not secrets.compare_digest(x_preview_access.encode(), expected.encode()):
        raise HTTPException(401, "Enter your preview access code.")
    if body.voice not in {"british", "current"} or not body.text.strip():
        raise HTTPException(400, "Choose a voice and enter a story.")
    with rate_lock:
        now = time.monotonic()
        while calls and calls[0] < now - 60:
            calls.popleft()
        if len(calls) >= 8:
            raise HTTPException(429, "Please wait a minute before another test.")
        calls.append(now)
    try:
        audio, provider = await run_in_threadpool(
            (fish if body.voice == "british" else joanna).synthesize, body.text,
        )
    except Exception:
        raise HTTPException(502, "Audio is unavailable. Please try again shortly.")
    return Response(audio, media_type="audio/mpeg", headers={
        "X-Story-TTS-Provider": provider, "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
    })
