import io
import logging
import pathlib
import wave

import httpx
import numpy as np

log = logging.getLogger(__name__)


WHISPER_MODELS = [
    {"name": "tiny.en",          "size_mb": 75,    "tier": "fast"},
    {"name": "base.en",          "size_mb": 145,   "tier": "fast"},
    {"name": "small.en",         "size_mb": 240,   "tier": "balanced"},
    {"name": "distil-medium.en", "size_mb": 600,   "tier": "balanced"},
    {"name": "medium.en",        "size_mb": 770,   "tier": "accurate"},
    {"name": "distil-large-v3",  "size_mb": 1500,  "tier": "accurate"},
    {"name": "large-v3-turbo",   "size_mb": 1500,  "tier": "accurate"},
    {"name": "large-v3",         "size_mb": 2900,  "tier": "best"},
]


def whisper_cache_status(model_name: str) -> str:
    """Returns one of: 'cached', 'incomplete', 'available'."""
    cache_dir = (
        pathlib.Path.home()
        / ".cache/huggingface/hub"
        / f"models--Systran--faster-whisper-{model_name}"
    )
    if not cache_dir.exists():
        return "available"
    blobs = cache_dir / "blobs"
    if not blobs.exists() or not any(blobs.iterdir()):
        return "available"
    if any(p.name.endswith(".incomplete") for p in blobs.iterdir()):
        return "incomplete"
    return "cached"


def _audio_to_wav_bytes(audio: np.ndarray, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes((audio * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


class TranscribeProvider:
    """Base interface. Subclasses implement transcribe()."""
    def transcribe(self, audio: np.ndarray) -> str:
        raise NotImplementedError


class LocalFasterWhisper(TranscribeProvider):
    """Local CPU/CUDA transcription via faster-whisper."""

    def __init__(self, model: str, device: str, compute_type: str, language: str, initial_prompt: str = ""):
        from faster_whisper import WhisperModel

        log.info("loading whisper model=%s device=%s compute=%s", model, device, compute_type)
        self.model = WhisperModel(model, device=device, compute_type=compute_type)
        self.language = language
        self.initial_prompt = initial_prompt or None

        log.info("pre-warming whisper...")
        warmup = np.zeros(16000, dtype=np.float32)
        list(self.model.transcribe(warmup, language=language, beam_size=1, without_timestamps=True)[0])
        log.info("whisper warm")

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _info = self.model.transcribe(
            audio,
            language=self.language,
            vad_filter=False,
            beam_size=1,
            without_timestamps=True,
            condition_on_previous_text=False,
            initial_prompt=self.initial_prompt,
        )
        return " ".join(s.text for s in segments).strip()


class OpenAICompatibleWhisper(TranscribeProvider):
    """Remote OpenAI-compatible Whisper API (Speaches, Groq, OpenAI, ...).

    Sync — call from a worker thread (already done via asyncio.to_thread in the pipeline).
    """

    def __init__(self, endpoint: str, api_key: str, model: str, language: str, initial_prompt: str = "", timeout: float = 60.0):
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key or ""
        self.model = model
        self.language = language
        self.initial_prompt = initial_prompt or ""
        self._client = httpx.Client(timeout=timeout)
        log.info("remote whisper provider ready: %s model=%s", self.endpoint, self.model)

    def transcribe(self, audio: np.ndarray) -> str:
        wav = _audio_to_wav_bytes(audio)
        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        files = {"file": ("audio.wav", wav, "audio/wav")}
        data = {
            "model": self.model,
            "response_format": "json",
        }
        if self.language:
            data["language"] = self.language
        if self.initial_prompt:
            data["prompt"] = self.initial_prompt
        r = self._client.post(
            f"{self.endpoint}/v1/audio/transcriptions",
            headers=headers,
            files=files,
            data=data,
        )
        r.raise_for_status()
        return r.json().get("text", "").strip()


# Back-compat alias so older imports still work.
Transcriber = LocalFasterWhisper
