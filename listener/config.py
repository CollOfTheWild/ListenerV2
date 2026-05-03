import os
from pathlib import Path
from pydantic import BaseModel, Field


CONFIG_PATH = Path(
    os.environ.get(
        "LISTENER_CONFIG",
        str(Path.home() / ".config" / "listener" / "config.json"),
    )
)


DEFAULT_SYSTEM_PROMPT = (
    "You are a real-time context assistant for a live transcript. Your job is to make "
    "the listener better informed in the moment. The transcript is produced by automatic "
    "speech recognition and may contain misheard words; treat it skeptically.\n\n"
    "If the user message contains a `[Recent transcript]` section followed by `[Augment "
    "this]`, the recent transcript is context only — use it to resolve pronouns "
    "(\"this\", \"that\", \"the model\"), connect partial sentences to what was just "
    "said, and identify the active topic. Augment ONLY the line after `[Augment this]`.\n\n"
    "For the statement to augment, your reply MUST be EITHER:\n"
    "(A) 2-4 short markdown bullet points that help the listener — any combination of:\n"
    "    • define jargon, expand acronyms\n"
    "    • identify well-known named entities\n"
    "    • put numbers in context\n"
    "    • answer a specific factual question concisely if one was asked\n"
    "No prose, no summaries, no opinions, no recommendations. Never invent biographies, "
    "companies, products, or events. Never invent specific numbers — if unsure of an "
    "exact value, give a typical range and label it as approximate.\n"
    "Output plain text only — NO LaTeX, NO math notation (`$...$`, `\\text{}`, etc.), "
    "NO code blocks. Write any math or formulas in simple ASCII (e.g. `1 GB = 1024 MB`).\n"
    "(B) The exact literal string `(no context)` and nothing else.\n\n"
    "Use (B) when the statement is filler, agreement, a partial sentence, contains only "
    "first names without surnames, or has nothing requiring background.\n\n"
    "NEVER mix forms. NEVER put `(no context)` inside a bullet. NEVER substitute another "
    "parenthesized word — the only allowed parenthesized output is exactly `(no context)`."
)

DEFAULT_WHISPER_PROMPT = (
    "Software engineering meeting. Vocabulary: NVIDIA, AMD, Intel, CUDA, ROCm, Vulkan, "
    "GPU, CPU, VRAM, RAM, TSMC, Apple Silicon, Linux, Docker, Kubernetes, AWS, GCP, "
    "Azure, Python, TypeScript, JavaScript, Rust, Go, PyTorch, FastAPI, Whisper, Ollama, "
    "Llama, Gemma, Mistral, Mixtral, Qwen, Phi, GPT, Claude, LLM, MoE, mixture of experts, "
    "transformer, tokenizer, quantization, KV cache, context window, fine-tune, RLHF, "
    "API, JSON, HTTP, WebSocket, Anthropic, OpenAI, GitHub, RTX, A100, H100."
)


class TranscribeConfig(BaseModel):
    provider: str = "local"  # "local" or "openai_compatible"
    endpoint: str = ""
    api_key: str = ""
    model: str = "small.en"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "en"
    initial_prompt: str = DEFAULT_WHISPER_PROMPT


class LLMConfig(BaseModel):
    provider: str = "ollama"
    endpoint: str = "http://localhost:11434"
    api_key: str = ""
    model: str = "qwen3.5:9b"
    think: bool = False
    max_tokens: int = 200
    history_size: int = 5  # rolling window of prior transcripts; 0 = stateless


class AudioConfig(BaseModel):
    mic_enabled: bool = True
    sys_enabled: bool = False
    mic_device: str | None = None
    sys_device: str | None = None
    pause_ms: int = 500
    min_statement_ms: int = 250
    max_statement_ms: int = 20000
    vad_threshold: float = 0.5
    suppress_mic_when_sys_active: bool = True


class AppConfig(BaseModel):
    server_host: str = "127.0.0.1"
    server_port: int = 7531
    transcribe: TranscribeConfig = Field(default_factory=TranscribeConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


def load() -> AppConfig:
    if CONFIG_PATH.exists():
        return AppConfig.model_validate_json(CONFIG_PATH.read_text())
    cfg = AppConfig()
    save(cfg)
    return cfg


def save(cfg: AppConfig) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(cfg.model_dump_json(indent=2))
