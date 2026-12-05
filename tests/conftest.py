"""Shared test helpers. No test needs network, a Groq key or a database."""

import json
from types import SimpleNamespace

import pytest

from ticketpilot import db


def tool_call(name, arguments, call_id="call_1"):
    """Build an object shaped like a Groq tool call."""
    return SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(arguments)))


def llm_response(content=None, tool_calls=None, prompt_tokens=100, completion_tokens=20):
    """Build an object shaped like a Groq chat completion response."""
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)],
                           usage=SimpleNamespace(prompt_tokens=prompt_tokens,
                                                 completion_tokens=completion_tokens))


class FakeLLM:
    """Fake Groq client: returns pre-written responses in order and records the requests."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        # Mimic the client.chat.completions.create(...) attribute chain.
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):  # lets a test simulate an API error
            raise response
        return response


MACHINES = {
    "VM-102": {"id": "VM-102", "site": "Paris-La-Defense", "type": "vending", "status": "error",
               "temperature_c": None, "error_code": "E42_MOTOR"},
    "FR-201": {"id": "FR-201", "site": "Paris-La-Defense", "type": "fridge", "status": "ok",
               "temperature_c": 4.1, "error_code": None},
}


@pytest.fixture
def fake_db(monkeypatch):
    """Replace every database function with in-memory fakes. Returns the created interventions."""
    created = []

    def insert_intervention(machine_id, priority, reason):
        created.append({"machine_id": machine_id, "priority": priority, "reason": reason})
        return len(created)

    monkeypatch.setattr(db, "get_machine", lambda machine_id: MACHINES.get(machine_id.upper()))
    monkeypatch.setattr(db, "get_stock", lambda site, product: (
        [{"site": "Paris-La-Defense", "product": "salad", "quantity": 0, "expired": False}]
        if "paris" in site.lower() and product == "salad" else []))
    monkeypatch.setattr(db, "list_sites", lambda: ["Paris-La-Defense", "Lyon-Part-Dieu"])
    monkeypatch.setattr(db, "insert_intervention", insert_intervention)
    return created
