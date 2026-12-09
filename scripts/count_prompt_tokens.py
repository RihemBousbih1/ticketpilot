"""Measure the size of the v2 and v3 system prompts in real tokens.

Usage: python scripts/count_prompt_tokens.py
Needs GROQ_API_KEY. Sends tiny requests (at most 16 output tokens) and reads
usage.prompt_tokens, which is counted by Groq
with the model's own tokenizer. The same fixed user message "x" is sent each time, so the
difference between two requests is exactly the difference between the two prompts.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from groq import Groq  # noqa: E402

from ticketpilot import agent, config, tools  # noqa: E402


def prompt_tokens(client, system_prompt: str, with_tools: bool) -> int:
    extra = {"tools": tools.TOOL_SCHEMAS} if with_tools else {}
    response = client.chat.completions.create(
        model=config.MODEL,
        messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": "x"}],
        max_completion_tokens=16, reasoning_effort=config.REASONING_EFFORT or None, **extra)
    return response.usage.prompt_tokens


def main():
    client = Groq(api_key=config.get_api_key())
    empty = prompt_tokens(client, "", with_tools=False)
    print(f"model: {config.MODEL}")
    for name, text in agent.PROMPTS.items():
        alone = prompt_tokens(client, text, with_tools=False)
        first_request = prompt_tokens(client, text, with_tools=True)
        print(f"{name:>5}: {len(text):5d} characters, {alone - empty:4d} tokens for the prompt alone, "
              f"{first_request:5d} tokens for the whole first request (prompt + 4 tool schemas + ticket 'x')")


if __name__ == "__main__":
    main()
