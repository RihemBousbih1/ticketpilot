"""Flask API.

Run:  flask --app ticketpilot.api run --host 0.0.0.0 --port 5000
"""

import json
import os
import time
import uuid
from datetime import datetime, timezone

from flask import Flask, jsonify, request

from ticketpilot import agent, config
from ticketpilot.logging_utils import get_logger

app = Flask(__name__)
logger = get_logger()

MAX_TICKET_LENGTH = 5000  # characters; protects the LLM budget from huge inputs


@app.get("/health")
def health():
    """Simple liveness check."""
    return jsonify({"status": "ok"})


@app.post("/triage")
def triage_ticket():
    """Receive {"text": "...", "ticket_id": "optional"} and return the triage as JSON."""
    data = request.get_json(silent=True) or {}  # silent: bad JSON gives None instead of an exception
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Field 'text' is required."}), 400
    if len(text) > MAX_TICKET_LENGTH:
        return jsonify({"error": f"Ticket longer than {MAX_TICKET_LENGTH} characters."}), 400
    ticket_id = str(data.get("ticket_id") or uuid.uuid4().hex[:8])

    start = time.perf_counter()
    try:
        outcome = agent.triage(text)
    except Exception as error:  # LLM down, database down, missing API key...
        latency_ms = round((time.perf_counter() - start) * 1000)
        logger.error("triage_failed", extra={"fields": {
            "ticket_id": ticket_id, "latency_ms": latency_ms, "error": repr(error)}})
        return jsonify({"ticket_id": ticket_id, "error": "Triage failed, please retry later."}), 502
    latency_ms = round((time.perf_counter() - start) * 1000)

    meta = outcome["meta"]
    model = meta.get("model", config.MODEL)
    cost = config.estimate_cost(meta["prompt_tokens"], meta["completion_tokens"], model)
    result = outcome["result"]

    # One structured log line per request: what a monitoring dashboard would read.
    logger.info("triage", extra={"fields": {
        "ticket_id": ticket_id,
        "latency_ms": latency_ms,
        "model": model,
        "ticket_type": meta.get("ticket_type"),
        "llm_calls": meta["llm_calls"],
        "prompt_tokens": meta["prompt_tokens"],
        "completion_tokens": meta["completion_tokens"],
        "total_tokens": meta["prompt_tokens"] + meta["completion_tokens"],
        "estimated_cost_usd": round(cost, 6),
        "tools_called": meta["tools_called"],
        "cache_hits": meta.get("cache_hits", 0),
        "recovered_errors": meta.get("recovered_errors", 0),          # Groq malformed generations retried
        "final_answer_reminder": meta.get("final_answer_reminder", False),
        "handoff_reason": meta.get("handoff_reason"),
        "category": result["category"],
        "priority": result["priority"],
        "needs_human": result["needs_human"],
        "confidence": result["confidence"],
    }})

    return jsonify({"ticket_id": ticket_id, **result,
                    "meta": {"latency_ms": latency_ms, "estimated_cost_usd": round(cost, 6),
                             "tools_called": meta["tools_called"]}})


@app.post("/escalations")
def log_escalation():
    """Append an escalated ticket (sent by the n8n workflow) to a JSON Lines file."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "JSON object expected."}), 400
    record = {"received_at": datetime.now(timezone.utc).isoformat(), **data}
    os.makedirs(os.path.dirname(config.ESCALATIONS_FILE) or ".", exist_ok=True)
    with open(config.ESCALATIONS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    logger.info("escalation_logged", extra={"fields": {"ticket_id": data.get("ticket_id")}})
    return jsonify({"status": "logged"}), 201
