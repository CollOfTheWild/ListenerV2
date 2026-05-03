import asyncio
import logging
import subprocess
from dataclasses import dataclass

import numpy as np
import sounddevice as sd

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
VAD_FRAME_SAMPLES = 512  # silero v5 requires exactly 512 @ 16khz


@dataclass
class Utterance:
    source: str
    audio: np.ndarray
    duration_ms: int


class CaptureSync:
    """Shared state between parallel capture pipelines for cross-source coordination."""
    def __init__(self):
        self.active_sources: set[str] = set()


class CapturePipeline:
    """Generic VAD/utterance pipeline. Subclasses provide audio via _produce()."""

    def __init__(
        self,
        source: str,
        pause_ms: int,
        min_ms: int,
        max_ms: int,
        vad_threshold: float,
        output_queue: asyncio.Queue,
        sync: "CaptureSync | None" = None,
        suppress_when: list[str] | None = None,
    ):
        self.source = source
        self.pause_samples = pause_ms * SAMPLE_RATE // 1000
        self.min_samples = min_ms * SAMPLE_RATE // 1000
        self.max_samples = max_ms * SAMPLE_RATE // 1000
        self.vad_threshold = vad_threshold
        self.output_queue = output_queue
        self._raw_q: asyncio.Queue[np.ndarray] = asyncio.Queue()
        self.sync = sync
        self.suppress_when = set(suppress_when or [])

    async def _produce(self):
        """Subclass: continuously push float32 numpy arrays into self._raw_q."""
        raise NotImplementedError

    async def run(self):
        import torch
        from silero_vad import load_silero_vad

        vad = load_silero_vad()
        producer = asyncio.create_task(self._produce(), name=f"audio-prod-{self.source}")
        try:
            await self._consume(vad, torch)
        finally:
            # Defensive cleanup: if we were cancelled mid-speech, the per-iteration
            # _leave_speech() never ran and our source would stay stuck in
            # active_sources, permanently suppressing other pipelines.
            if self.sync:
                self.sync.active_sources.discard(self.source)
            producer.cancel()
            try:
                await producer
            except (asyncio.CancelledError, Exception):
                pass
            log.info("[%s] capture stopped", self.source)

    async def _consume(self, vad, torch):
        frame_buf = np.zeros(0, dtype=np.float32)
        speech_chunks: list[np.ndarray] = []
        speech_samples = 0
        silence_samples = 0
        in_speech = False
        suppressed = False  # set if a suppressing source was active any time during this speech

        def _check_suppression() -> bool:
            if self.sync and self.suppress_when:
                return bool(self.sync.active_sources & self.suppress_when)
            return False

        def _enter_speech():
            if self.sync:
                self.sync.active_sources.add(self.source)

        def _leave_speech():
            if self.sync:
                self.sync.active_sources.discard(self.source)

        while True:
            chunk = await self._raw_q.get()
            frame_buf = np.concatenate([frame_buf, chunk])

            while len(frame_buf) >= VAD_FRAME_SAMPLES:
                frame = frame_buf[:VAD_FRAME_SAMPLES]
                frame_buf = frame_buf[VAD_FRAME_SAMPLES:]

                tensor = torch.from_numpy(frame)
                prob = float(vad(tensor, SAMPLE_RATE).item())
                is_speech = prob >= self.vad_threshold

                if is_speech:
                    if not in_speech:
                        log.info("[%s] speech START (p=%.2f)", self.source, prob)
                        _enter_speech()
                        suppressed = _check_suppression()
                    speech_chunks.append(frame)
                    speech_samples += VAD_FRAME_SAMPLES
                    silence_samples = 0
                    in_speech = True
                    if _check_suppression():
                        suppressed = True
                elif in_speech:
                    speech_chunks.append(frame)
                    silence_samples += VAD_FRAME_SAMPLES
                    if _check_suppression():
                        suppressed = True
                    if silence_samples >= self.pause_samples:
                        log.info(
                            "[%s] speech END after %dms speech, %dms silence%s",
                            self.source,
                            speech_samples * 1000 // SAMPLE_RATE,
                            silence_samples * 1000 // SAMPLE_RATE,
                            " (suppressed)" if suppressed else "",
                        )
                        if not suppressed:
                            await self._finalize(speech_chunks, speech_samples)
                        speech_chunks, speech_samples, silence_samples = [], 0, 0
                        in_speech = False
                        suppressed = False
                        _leave_speech()

                if in_speech and speech_samples >= self.max_samples:
                    if not suppressed:
                        await self._finalize(speech_chunks, speech_samples)
                    speech_chunks, speech_samples, silence_samples = [], 0, 0
                    in_speech = False
                    suppressed = False
                    _leave_speech()
                    vad.reset_states()

    async def _finalize(self, chunks: list[np.ndarray], speech_samples: int):
        if speech_samples < self.min_samples or not chunks:
            log.info(
                "[%s] utterance dropped: %dms < min %dms",
                self.source,
                speech_samples * 1000 // SAMPLE_RATE,
                self.min_samples * 1000 // SAMPLE_RATE,
            )
            return
        audio = np.concatenate(chunks)
        duration_ms = int(len(audio) / SAMPLE_RATE * 1000)
        log.info("[%s] utterance emitted: %dms", self.source, duration_ms)
        await self.output_queue.put(
            Utterance(source=self.source, audio=audio, duration_ms=duration_ms)
        )


class MicCapture(CapturePipeline):
    """Microphone capture via sounddevice."""

    def __init__(self, *, device: str | None, **kw):
        super().__init__(source="mic", **kw)
        self.device = device

    async def _produce(self):
        loop = asyncio.get_running_loop()

        def cb(indata, frames, time_info, status):
            if status:
                log.warning("[mic] audio status: %s", status)
            mono = indata[:, 0].copy()
            try:
                loop.call_soon_threadsafe(self._raw_q.put_nowait, mono)
            except RuntimeError:
                pass

        stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=VAD_FRAME_SAMPLES,
            device=self.device,
            callback=cb,
        )
        stream.start()
        log.info("[mic] capture started (device=%s)", self.device or "default")
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise
        finally:
            stream.stop()
            stream.close()


class SystemCapture(CapturePipeline):
    """System audio capture via parec on the default sink's monitor source.

    Uses pulseaudio-utils' parec, which talks to pipewire-pulse on PipeWire systems.
    This is more reliable than pw-record because PA-style monitor names bypass
    WirePlumber's auto-routing for capture streams.
    """

    def __init__(self, *, target: str | None, **kw):
        super().__init__(source="sys", **kw)
        self.target = target  # if None, auto-detect default sink monitor

    async def _produce(self):
        target = self.target or _find_default_monitor()
        if not target:
            raise RuntimeError(
                "could not find default sink monitor "
                "(need pactl from pulseaudio-utils)"
            )
        log.info("[sys] starting parec device=%s", target)
        proc = await asyncio.create_subprocess_exec(
            "parec",
            "--device", target,
            "--rate", str(SAMPLE_RATE),
            "--channels", "1",
            "--format", "float32le",
            "--latency-msec", "32",
            "--raw",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        chunk_bytes = VAD_FRAME_SAMPLES * 4  # float32
        try:
            while True:
                data = await proc.stdout.readexactly(chunk_bytes)
                arr = np.frombuffer(data, dtype=np.float32).copy()
                await self._raw_q.put(arr)
        except asyncio.IncompleteReadError:
            stderr = (await proc.stderr.read()).decode(errors="replace")[:500]
            log.error("[sys] parec ended early: %s", stderr.strip())
        except asyncio.CancelledError:
            raise
        finally:
            try:
                proc.terminate()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                proc.kill()
            log.info("[sys] parec stopped")


def _find_default_monitor() -> str:
    """Resolve the monitor source name of the current default audio sink via pactl."""
    try:
        out = subprocess.check_output(["pactl", "info"], text=True, timeout=3)
    except (FileNotFoundError, subprocess.SubprocessError) as e:
        log.warning("pactl info failed: %s", e)
        return ""
    for line in out.splitlines():
        if line.startswith("Default Sink:"):
            sink = line.split(":", 1)[1].strip()
            return f"{sink}.monitor"
    return ""
