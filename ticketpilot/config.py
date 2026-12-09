"""All settings in one place, read from environment variables (or a local .env file)."""

import os

from dotenv import load_dotenv

# Reads a .env file if there is one, without overriding variables already set.
load_dotenv()


def _flag(name: str, default: bool) -> bool:
    """Read a boolean environment variable ("1", "true", "yes" mean True)."""
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


# Groq model used by the agent. It must support tool calling.
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

# Smaller, cheaper model, used only for "simple" tickets when ROUTING is on (see router.py).
SMALL_MODEL = os.getenv("GROQ_SMALL_MODEL", "openai/gpt-oss-20b")

# v3 optimizations. Each one can be turned off, so their effect can be measured separately.
# "v2" by default: the shorter prompt lowered quality in the evaluation (see README, step A2).
PROMPT_VERSION = os.getenv("TICKETPILOT_PROMPT", "v2")      # "v2", "short" or "short_a"
TOOL_CACHE = _flag("TICKETPILOT_TOOL_CACHE", True)          # reuse identical lookups within one ticket
ROUTING = _flag("TICKETPILOT_ROUTING", False)               # send simple tickets to SMALL_MODEL

# gpt-oss models "think" before answering; "low" keeps latency and tokens down.
# Set GROQ_REASONING_EFFORT to an empty string for models that do not support it.
REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")

DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://ticketpilot:ticketpilot@localhost:5432/ticketpilot"
)

# Price in US dollars per million tokens, used only to ESTIMATE cost in logs.
# Defaults: gpt-oss-120b rates reported for Groq in December 2026 (not verified
# on groq.com). Check https://groq.com/pricing and override if they changed.
PRICE_INPUT_PER_M = float(os.getenv("GROQ_PRICE_INPUT_PER_M", "0.33"))
PRICE_OUTPUT_PER_M = float(os.getenv("GROQ_PRICE_OUTPUT_PER_M", "0.71"))

# Same for SMALL_MODEL. Defaults: gpt-oss-20b rates reported by third-party trackers
# in December 2026 ($0.075 input, $0.30 output), also not verified on groq.com.
SMALL_PRICE_INPUT_PER_M = float(os.getenv("GROQ_SMALL_PRICE_INPUT_PER_M", "0.075"))
SMALL_PRICE_OUTPUT_PER_M = float(os.getenv("GROQ_SMALL_PRICE_OUTPUT_PER_M", "0.30"))

# Below this confidence the ticket goes to a human and no intervention is created.
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.6"))

# Maximum number of LLM calls for one ticket (protects against endless tool loops).
MAX_STEPS = 6

# File where the n8n workflow sends escalated tickets (via POST /escalations).
ESCALATIONS_FILE = os.getenv("ESCALATIONS_FILE", "logs/escalations.jsonl")


def get_api_key() -> str:
    """Return the Groq API key, or fail with a clear message. Never hard-code it."""
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is not set. Put it in your environment or in a .env file.")
    return key


def estimate_cost(prompt_tokens: int, completion_tokens: int, model: str = None) -> float:
    """Estimated cost in US dollars for the given token counts (MODEL prices by default)."""
    if model is not None and model == SMALL_MODEL and model != MODEL:
        price_in, price_out = SMALL_PRICE_INPUT_PER_M, SMALL_PRICE_OUTPUT_PER_M
    else:
        price_in, price_out = PRICE_INPUT_PER_M, PRICE_OUTPUT_PER_M
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1_000_000
