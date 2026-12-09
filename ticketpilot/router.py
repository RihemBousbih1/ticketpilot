"""Model routing: pick a model from the ticket text, before any LLM call.

Rule (deterministic, no extra LLM call, so it adds no latency):
- "complex": the ticket names a machine (VM-xxx or FR-xxx). These tickets can lead to a
  technician intervention, so they keep the main model.
- "simple": no machine ID. No intervention can be grounded on a real machine, the expected
  work is at most one stock lookup (availability questions, payment questions,
  out-of-scope requests), so a smaller, cheaper model is tried.

Anything that looks even slightly like a machine ID counts as "complex": when in doubt,
the main model is used.
"""

import re

from ticketpilot import config

# VM-102, fr-202, "VM 102", "VM102": all count as a machine ID.
MACHINE_ID_PATTERN = re.compile(r"\b(?:VM|FR)\s?-?\s?\d+", re.IGNORECASE)


def ticket_type(ticket_text: str) -> str:
    """Return "complex" if the ticket names a machine, otherwise "simple"."""
    return "complex" if MACHINE_ID_PATTERN.search(ticket_text or "") else "simple"


def choose_model(ticket_text: str, routing: bool) -> tuple:
    """Return (model, ticket_type). Without routing, every ticket uses config.MODEL."""
    kind = ticket_type(ticket_text)
    if routing and kind == "simple":
        return config.SMALL_MODEL, kind
    return config.MODEL, kind
