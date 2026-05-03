import asyncio
import logging
import re
import time
import uuid
from collections import deque
from typing import Awaitable, Callable

from . import config
from .audio import CaptureSync, MicCapture, SystemCapture, Utterance
from .llm import OllamaClient
from .transcribe import LocalFasterWhisper, OpenAICompatibleWhisper, TranscribeProvider

log = logging.getLogger(__name__)

_PAREN_ONLY = re.compile(r"\([^()]{0,40}\)")


def _is_no_context(text: str) -> bool:
    s = text.strip().lower()
    while s and s[0] in "-*•·>: \t":
        s = s[1:].lstrip()
    s = s.rstrip(" \t.")
    if s in {"(no context)", "no context"}:
        return True
    # Catch model improvisations on the format, e.g. "(jensen)" or "(2)".
    if _PAREN_ONLY.fullmatch(s):
        return True
    return False


class Pipeline:
    def __init__(self, cfg: config.AppConfig, broadcast: Callable[[dict], Awaitable[None]]):
        self.cfg = cfg
        self.broadcast = broadcast
        self.utterance_q: asyncio.Queue[Utterance] = asyncio.Queue()
        self.statement_q: asyncio.Queue[dict] = asyncio.Queue()
        self.transcriber: TranscribeProvider | None = None
        self.llm: OllamaClient | None = None
        self.tasks: list[asyncio.Task] = []
        self._mic_task: asyncio.Task | None = None
        self._sys_task: asyncio.Task | None = None
        self._whisper_swap_lock = asyncio.Lock()
        self._history: deque[str] = deque(maxlen=max(0, cfg.llm.history_size))
        # Remember the last non-zero history size so toggling off→on restores it.
        self._last_history_size: int = cfg.llm.history_size if cfg.llm.history_size > 0 else 5
        self._capture_sync = CaptureSync()

    def _config_event(self) -> dict:
        return {
            "type": "config",
            "transcribe": {
                "provider": self.cfg.transcribe.provider,
                "endpoint": self.cfg.transcribe.endpoint,
                "model": self.cfg.transcribe.model,
                "device": self.cfg.transcribe.device,
                "compute_type": self.cfg.transcribe.compute_type,
                "language": self.cfg.transcribe.language,
                "initial_prompt": self.cfg.transcribe.initial_prompt,
            },
            "llm": {
                "provider": self.cfg.llm.provider,
                "endpoint": self.cfg.llm.endpoint,
                "model": self.cfg.llm.model,
                "think": self.cfg.llm.think,
                "max_tokens": self.cfg.llm.max_tokens,
                "history_size": self.cfg.llm.history_size,
            },
            "audio": {
                "mic_enabled": self.cfg.audio.mic_enabled,
                "sys_enabled": self.cfg.audio.sys_enabled,
                "pause_ms": self.cfg.audio.pause_ms,
                "min_statement_ms": self.cfg.audio.min_statement_ms,
                "max_statement_ms": self.cfg.audio.max_statement_ms,
                "vad_threshold": self.cfg.audio.vad_threshold,
            },
            "system_prompt": self.cfg.system_prompt,
        }

    def _build_transcriber(self) -> TranscribeProvider:
        t = self.cfg.transcribe
        if t.provider == "openai_compatible":
            return OpenAICompatibleWhisper(
                endpoint=t.endpoint,
                api_key=t.api_key,
                model=t.model,
                language=t.language,
                initial_prompt=t.initial_prompt,
            )
        return LocalFasterWhisper(
            t.model, t.device, t.compute_type, t.language, t.initial_prompt
        )

    async def update_whisper_model(self, model: str):
        async with self._whisper_swap_lock:
            if model == self.cfg.transcribe.model and self.transcriber is not None:
                return
            await self.broadcast({"type": "status", "msg": f"loading whisper {model}…"})
            prev_model = self.cfg.transcribe.model
            self.cfg.transcribe.model = model
            try:
                new_t = await asyncio.to_thread(self._build_transcriber)
            except Exception as e:
                self.cfg.transcribe.model = prev_model
                log.exception("whisper swap failed")
                await self.broadcast({"type": "status", "msg": f"whisper {model} failed: {e}", "level": "error"})
                raise
            old = self.transcriber
            self.transcriber = new_t
            config.save(self.cfg)
            log.info("whisper model switched to %s", model)
            del old
            await self.broadcast({"type": "status", "msg": f"whisper {model} ready"})
            await self.broadcast(self._config_event())

    async def update_llm_model(self, model: str):
        self.cfg.llm.model = model
        config.save(self.cfg)
        self.llm = OllamaClient(
            endpoint=self.cfg.llm.endpoint,
            model=model,
            system_prompt=self.cfg.system_prompt,
            think=self.cfg.llm.think,
            max_tokens=self.cfg.llm.max_tokens,
        )
        log.info("llm model switched to %s", model)
        await self.broadcast(self._config_event())

    async def start(self):
        await self.broadcast(self._config_event())
        msg = (
            f"loading whisper {self.cfg.transcribe.model}..."
            if self.cfg.transcribe.provider == "local"
            else f"connecting to remote whisper at {self.cfg.transcribe.endpoint}..."
        )
        await self.broadcast({"type": "status", "msg": msg})
        try:
            self.transcriber = await asyncio.to_thread(self._build_transcriber)
        except Exception as e:
            log.exception("whisper init failed")
            await self.broadcast({"type": "status", "msg": f"whisper init failed: {e}", "level": "error"})
            return
        await self.broadcast({"type": "status", "msg": f"whisper {self.cfg.transcribe.model} ready"})

        self.llm = OllamaClient(
            endpoint=self.cfg.llm.endpoint,
            model=self.cfg.llm.model,
            system_prompt=self.cfg.system_prompt,
            think=self.cfg.llm.think,
            max_tokens=self.cfg.llm.max_tokens,
        )

        if self.cfg.audio.mic_enabled:
            self._start_mic()
        if self.cfg.audio.sys_enabled:
            self._start_sys()

        self.tasks.append(asyncio.create_task(self._transcribe_loop(), name="transcribe"))
        for i in range(2):
            self.tasks.append(asyncio.create_task(self._llm_worker(), name=f"llm-{i}"))

        await self.broadcast({"type": "status", "msg": "ready"})

    def _start_mic(self):
        if self._mic_task is not None:
            return
        mic = MicCapture(
            device=self.cfg.audio.mic_device,
            pause_ms=self.cfg.audio.pause_ms,
            min_ms=self.cfg.audio.min_statement_ms,
            max_ms=self.cfg.audio.max_statement_ms,
            vad_threshold=self.cfg.audio.vad_threshold,
            output_queue=self.utterance_q,
            sync=self._capture_sync,
            suppress_when=["sys"] if self.cfg.audio.suppress_mic_when_sys_active else [],
        )
        self._mic_task = asyncio.create_task(mic.run(), name="capture-mic")
        self.tasks.append(self._mic_task)

    def _start_sys(self):
        if self._sys_task is not None:
            return
        sysc = SystemCapture(
            target=self.cfg.audio.sys_device,
            pause_ms=self.cfg.audio.pause_ms,
            min_ms=self.cfg.audio.min_statement_ms,
            max_ms=self.cfg.audio.max_statement_ms,
            vad_threshold=self.cfg.audio.vad_threshold,
            output_queue=self.utterance_q,
            sync=self._capture_sync,
            suppress_when=[],
        )
        self._sys_task = asyncio.create_task(sysc.run(), name="capture-sys")
        self.tasks.append(self._sys_task)

    async def _stop_task(self, attr: str):
        task: asyncio.Task | None = getattr(self, attr)
        if task is None:
            return
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        if task in self.tasks:
            self.tasks.remove(task)
        setattr(self, attr, None)

    async def update_history_enabled(self, enabled: bool):
        """Toggle the rolling-window history. Off → clear and stop collecting.
        On → restore the previously-saved size and begin a fresh window."""
        if enabled:
            size = self._last_history_size
        else:
            if self.cfg.llm.history_size > 0:
                self._last_history_size = self.cfg.llm.history_size
            size = 0
        self.cfg.llm.history_size = size
        config.save(self.cfg)
        self._history = deque(maxlen=max(0, size))
        log.info("history toggled %s (size=%d)", "ON" if enabled else "OFF", size)
        await self.broadcast(self._config_event())

    async def update_audio_source(self, which: str, enabled: bool):
        """which is 'mic' or 'sys'. Hot-toggles the capture pipeline."""
        if which == "mic":
            self.cfg.audio.mic_enabled = enabled
            if enabled:
                self._start_mic()
            else:
                await self._stop_task("_mic_task")
        elif which == "sys":
            self.cfg.audio.sys_enabled = enabled
            if enabled:
                self._start_sys()
            else:
                await self._stop_task("_sys_task")
        else:
            raise ValueError(f"unknown source {which}")
        config.save(self.cfg)
        await self.broadcast(self._config_event())

    async def _transcribe_loop(self):
        while True:
            utt = await self.utterance_q.get()
            stmt_id = uuid.uuid4().hex[:12]
            await self.broadcast({"type": "pending", "id": stmt_id, "source": utt.source})
            t0 = time.time()
            try:
                text = await asyncio.to_thread(self.transcriber.transcribe, utt.audio)
            except Exception as e:
                log.exception("whisper failed")
                await self.broadcast({"type": "transcript_error", "id": stmt_id, "msg": str(e)})
                continue
            transcribe_ms = int((time.time() - t0) * 1000)
            if not text:
                await self.broadcast({"type": "transcript_drop", "id": stmt_id})
                continue
            await self.broadcast(
                {
                    "type": "transcript",
                    "id": stmt_id,
                    "source": utt.source,
                    "text": text,
                    "duration_ms": utt.duration_ms,
                    "transcribe_ms": transcribe_ms,
                    "timestamp": time.time(),
                }
            )
            history_snapshot = list(self._history)
            self._history.append(text)
            await self.statement_q.put({
                "id": stmt_id,
                "text": text,
                "history": history_snapshot,
            })

    async def _llm_worker(self):
        while True:
            stmt = await self.statement_q.get()
            await self.broadcast({
                "type": "augment_start",
                "id": stmt["id"],
                "model": self.cfg.llm.model,
                "timestamp": time.time(),
            })
            buf = ""
            stats: dict = {}
            try:
                async for token in self.llm.stream_augment(
                    stmt["text"],
                    history=stmt.get("history") or None,
                    stats_out=stats,
                ):
                    buf += token
                    await self.broadcast({"type": "augment_token", "id": stmt["id"], "token": token})
            except Exception as e:
                log.exception("llm failed")
                await self.broadcast({"type": "augment_error", "id": stmt["id"], "msg": str(e)})
                continue
            no_context = _is_no_context(buf)
            await self.broadcast({
                "type": "augment_end",
                "id": stmt["id"],
                "no_context": no_context,
                "stats": stats,
                "timestamp": time.time(),
            })

    async def stop(self):
        for t in self.tasks:
            t.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks.clear()
