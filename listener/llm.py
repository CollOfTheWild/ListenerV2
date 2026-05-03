import json
import logging
from typing import AsyncIterator

import httpx

log = logging.getLogger(__name__)


class OllamaClient:
    """Streaming Ollama /api/chat client. One-shot, no conversation history."""

    def __init__(
        self,
        endpoint: str,
        model: str,
        system_prompt: str,
        think: bool = False,
        max_tokens: int = 200,
    ):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.system_prompt = system_prompt
        self.think = think
        self.max_tokens = max_tokens

    async def stream_augment(
        self,
        statement: str,
        history: list[str] | None = None,
        stats_out: dict | None = None,
    ) -> AsyncIterator[str]:
        # Always wrap with [Augment this] so the system prompt's instructions
        # apply uniformly. Without the marker, models tend to read the prompt
        # as expecting one and output (no context) for everything.
        if history:
            recent = "\n".join(f"- {h}" for h in history)
            user_content = (
                f"[Recent transcript]\n{recent}\n\n"
                f"[Augment this]\n{statement}"
            )
        else:
            user_content = f"[Augment this]\n{statement}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_content},
            ],
            "stream": True,
            "think": self.think,
            "options": {"num_predict": self.max_tokens},
        }
        timeout = httpx.Timeout(120.0, connect=5.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", f"{self.endpoint}/api/chat", json=payload) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        log.warning("bad ollama line: %r", line[:200])
                        continue
                    msg = data.get("message") or {}
                    content = msg.get("content", "")
                    if content:
                        yield content
                    if data.get("done"):
                        if stats_out is not None:
                            stats_out.update(self._build_stats(data))
                        return

    def _build_stats(self, data: dict) -> dict:
        total_ns = data.get("total_duration") or 0
        load_ns = data.get("load_duration") or 0
        prompt_ns = data.get("prompt_eval_duration") or 0
        gen_ns = data.get("eval_duration") or 0
        prompt_n = data.get("prompt_eval_count") or 0
        gen_n = data.get("eval_count") or 0

        def tps(n: int, ns: int) -> float:
            return (n / (ns / 1e9)) if ns > 0 else 0.0

        return {
            "model": self.model,
            "total_ms": round(total_ns / 1e6),
            "load_ms": round(load_ns / 1e6),
            "prompt_ms": round(prompt_ns / 1e6),
            "gen_ms": round(gen_ns / 1e6),
            "prompt_tokens": prompt_n,
            "gen_tokens": gen_n,
            "prompt_tps": round(tps(prompt_n, prompt_ns), 1),
            "gen_tps": round(tps(gen_n, gen_ns), 1),
            "total_tps": round(tps(prompt_n + gen_n, total_ns), 1),
        }
