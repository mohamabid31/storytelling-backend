"""Optional Fish Audio narration. Polly remains the default and whole-story fallback."""
import hashlib
import json
import logging
import os
import re
import threading
import time
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)
NARRATION = "warm, friendly British storyteller; natural expression, unhurried pace, clear words and gentle pauses"
FISH_URL = "https://api.fish.audio/v1/tts"


@dataclass(frozen=True)
class SpeechConfig:
    provider: str = "polly"
    api_key: str = field(default="", repr=False)
    voice_id: str = "5e34045cc3314c7383e774a6b64367a8"
    model: str = "s3-pro-free"

    @classmethod
    def from_env(cls):
        return cls(
            provider=os.getenv("STORY_TTS_PROVIDER", "polly").strip().lower(),
            api_key=os.getenv("FISH_API_KEY", "").strip(),
            voice_id=os.getenv("FISH_VOICE_ID", cls.voice_id).strip(),
            model=os.getenv("FISH_TTS_MODEL", "s3-pro-free").strip(),
        )


def narration_text(text):
    """Add delivery cues without rewriting story words or exposing them in the reader."""
    # Literal brackets must be read, rather than interpreted as provider instructions.
    clean = text.replace("[", "(").replace("]", ")")
    clean = clean.replace("<", "(").replace(">", ")")
    pattern = re.compile(r'"[^"\n]+"|“[^”\n]+”')
    output, end = [f"[{NARRATION}] "], 0
    for match in pattern.finditer(clean):
        output.append(clean[end:match.start()])
        # Attribute delivery only when a speech verb is attached to this quotation.
        before = re.split(r'[.!?\n]', clean[max(end, match.start() - 70):match.start()])[-1]
        after = clean[match.end():match.end() + 70]
        attribution = before + " " + re.split(r'[.!?\n]', after, maxsplit=1)[0]
        if re.search(r"\bwhisper(?:ed|s|ing)?\b", attribution, re.I):
            direction = "whispering gently, still clear and audible"
        elif re.search(r"\b(?:shout(?:ed|s)?|cried|yell(?:ed|s)?)\b", attribution, re.I):
            direction = "excited character dialogue, expressive but not harsh"
        else:
            direction = "natural, lively character dialogue"
        output.extend([f"[{direction}] ", match.group(), f" [{NARRATION}] "])
        end = match.end()
    output.append(clean[end:])
    return "".join(output)


class StorySpeech:
    def __init__(self, polly, config=None, opener=None, clock=time.monotonic):
        self.polly = polly
        self.config = config or SpeechConfig.from_env()
        self.opener = opener or urllib.request.urlopen
        self.clock = clock
        self.cache = OrderedDict()
        self.cache_bytes = 0
        self.lock = threading.Lock()

    def synthesize(self, text):
        text = (text or "").strip()
        if not text:
            raise ValueError("Text input is missing or empty.")
        if self.config.provider != "fish":
            return self._polly(text), "polly"
        # One lock prevents simultaneous replays generating the same paid audio twice.
        with self.lock:
            key = hashlib.sha256(text.encode()).hexdigest()
            hit = self.cache.get(key)
            if hit and self.clock() - hit[0] < 1800:
                self.cache.move_to_end(key)
                return hit[1], "fish"
            if hit:
                self.cache_bytes -= len(self.cache.pop(key)[1])
            try:
                audio = self._fish(text)
            except Exception as exc:
                # Never log response bodies, story text, credentials or signed URLs.
                logger.warning("Fish narration unavailable (%s); using Polly", type(exc).__name__)
                return self._polly(text), "polly"
            if len(audio) <= 32 * 1024 * 1024:
                self.cache[key] = (self.clock(), audio)
                self.cache_bytes += len(audio)
                while len(self.cache) > 32 or self.cache_bytes > 32 * 1024 * 1024:
                    _, (_, old) = self.cache.popitem(last=False)
                    self.cache_bytes -= len(old)
            return audio, "fish"

    def _fish(self, text):
        if not self.config.api_key or not self.config.voice_id:
            raise ValueError("Fish Audio configuration is incomplete")
        if self.config.model not in {"s3-pro-free", "s3-pro"}:
            raise ValueError("Unsupported Fish Audio model")
        body = json.dumps({
            "text": narration_text(text),
            "reference_id": self.config.voice_id,
            "format": "mp3",
            "normalize": True,
        }).encode()
        request = urllib.request.Request(FISH_URL, data=body, headers={
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
            "model": self.config.model,
        })
        # Do not automatically retry: a timed-out request may already be billed.
        with self.opener(request, timeout=45) as response:
            if response.status != 200:
                raise RuntimeError("Fish Audio synthesis failed")
            if "audio/" not in response.headers.get("Content-Type", "").lower():
                raise ValueError("Unexpected Fish Audio response")
            audio = response.read(32 * 1024 * 1024 + 1)
        if not audio or len(audio) > 32 * 1024 * 1024:
            raise ValueError("Invalid Fish Audio output size")
        if not (audio.startswith(b"ID3") or (len(audio) > 1 and audio[0] == 255 and audio[1] & 224 == 224)):
            raise ValueError("Fish Audio output is not MP3")
        return audio

    def _polly(self, text):
        parts = []
        for offset in range(0, len(text), 3000):
            response = self.polly.synthesize_speech(
                Text=text[offset:offset + 3000], OutputFormat="mp3", VoiceId="Joanna",
            )
            stream = response.get("AudioStream")
            if stream is None:
                raise RuntimeError("No audio generated from Polly")
            try:
                parts.append(stream.read())
            finally:
                stream.close()
        audio = b"".join(parts)
        if not audio:
            raise RuntimeError("No audio generated from Polly")
        return audio
