"""All settings in one place, read from environment variables (or a local .env file)."""

import os

from dotenv import load_dotenv

# Reads a .env file if there is one, without overriding variables already set.
load_dotenv()

# Groq model used by the agent. It must support tool calling.
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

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


def estimate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    """Estimated cost in US dollars for the given token counts."""
    return (prompt_tokens * PRICE_INPUT_PER_M + completion_tokens * PRICE_OUTPUT_PER_M) / 1_000_000
