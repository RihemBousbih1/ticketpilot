"""Flask API tests: the agent is replaced by a fake function."""

import io
import json
import logging

import pytest

from ticketpilot import agent, api, config
from ticketpilot.logging_utils import JsonFormatter


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ESCALATIONS_FILE", str(tmp_path / "escalations.jsonl"))
    return api.app.test_client()


def fake_triage(text):
    return {
        "result": {"category": "machine_fault", "priority": "high", "summary": "s",
                   "needs_human": False, "confidence": 0.9, "actions_taken": ["checked status of VM-102"]},
        "meta": {"tools_called": ["get_machine_status"], "llm_calls": 2,
                 "prompt_tokens": 1000, "completion_tokens": 100},
    }


def test_triage_returns_json_and_logs(client, monkeypatch):
    monkeypatch.setattr(agent, "triage", fake_triage)
    # Capture log lines in memory with the same JSON formatter as production.
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    api.logger.addHandler(handler)
    try:
        response = client.post("/triage", json={"text": "VM-102 broken", "ticket_id": "T1"})
    finally:
        api.logger.removeHandler(handler)

    assert response.status_code == 200
    body = response.get_json()
    for field in ("category", "priority", "summary", "actions_taken", "needs_human", "confidence"):
        assert field in body
    assert body["ticket_id"] == "T1"

    # The structured log line is valid JSON with latency, tokens, cost and tools.
    log = [json.loads(line) for line in stream.getvalue().splitlines() if '"triage"' in line][-1]
    assert log["total_tokens"] == 1100
    assert log["tools_called"] == ["get_machine_status"]
    assert log["estimated_cost_usd"] == pytest.approx(config.estimate_cost(1000, 100), abs=1e-6)
    assert "latency_ms" in log


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": 42}, {"text": "x" * 6000}])
def test_triage_rejects_bad_input(client, payload):
    assert client.post("/triage", json=payload).status_code == 400


def test_triage_returns_502_when_agent_fails(client, monkeypatch):
    def boom(text):
        raise RuntimeError("Groq down")
    monkeypatch.setattr(agent, "triage", boom)
    assert client.post("/triage", json={"text": "hi"}).status_code == 502


def test_escalation_is_appended_to_file(client):
    assert client.post("/escalations", json={"ticket_id": "T1", "priority": "high"}).status_code == 201
    client.post("/escalations", json={"ticket_id": "T2"})
    lines = open(config.ESCALATIONS_FILE, encoding="utf-8").read().splitlines()
    assert [json.loads(l)["ticket_id"] for l in lines] == ["T1", "T2"]
