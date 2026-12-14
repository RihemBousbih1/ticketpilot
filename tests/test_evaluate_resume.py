"""--resume in scripts/evaluate.py, tested offline with a fake agent and a fake daily-quota 429."""

import importlib.util
import json
from pathlib import Path

import groq
import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("evaluate_script", ROOT / "scripts" / "evaluate.py")
evaluate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluate)

LIMIT = 6  # first 6 tickets of eval/tickets.jsonl
TICKETS = [json.loads(line) for line in (ROOT / "eval" / "tickets.jsonl").read_text(encoding="utf-8").splitlines()
           if line.strip()][:LIMIT]
BY_TEXT = {t["text"]: t for t in TICKETS}


def daily_quota_error():
    response = httpx.Response(429, request=httpx.Request("POST", "https://api.groq.com"))
    return groq.RateLimitError("Rate limit reached for model `openai/gpt-oss-120b` on requests per day (RPD): "
                               "Limit 100, Used 100", response=response, body=None)


def fake_triage(stop_at=None, seen=None):
    """A fake agent.triage that answers each ticket with its label; raises a daily-quota 429 at `stop_at`."""
    def triage(text, **variant):
        ticket = BY_TEXT[text]
        if seen is not None:
            seen.append(ticket["id"])
        if ticket["id"] == stop_at:
            raise daily_quota_error()
        result = {"category": ticket["category"], "priority": ticket["priority"], "summary": "s",
                  "needs_human": ticket["needs_human"], "confidence": 0.9, "actions_taken": []}
        meta = {"tools_called": ticket["expected_tools"], "llm_calls": 2, "prompt_tokens": 1000,
                "completion_tokens": 100, "recovered_errors": 0, "final_answer_reminder": False,
                "handoff_reason": None, "model": "openai/gpt-oss-120b", "ticket_type": "complex",
                "cache_hits": 0, "llm_time_ms": 5, "tool_time_ms": 1}
        return {"result": result, "meta": meta}
    return triage


def run(monkeypatch, output, *extra, stop_at=None, seen=None):
    monkeypatch.setattr(evaluate.agent, "triage", fake_triage(stop_at, seen))
    evaluate.main(["--sleep", "0", "--limit", str(LIMIT), "--prompt", "v2", "--cache", "--no-routing",
                   "--output", str(output), *extra])


def shape(value):
    """The structure of a JSON value: keys and types, not the values themselves."""
    if isinstance(value, dict):
        return {k: shape(v) for k, v in value.items()}
    if isinstance(value, list):
        return [shape(v) for v in value[:1]]
    return type(value).__name__


def strip_times(results):
    """Remove what legitimately differs between two runs: wall-clock times and latencies."""
    metrics = {k: v for k, v in results["metrics"].items()
               if k not in ("started_at_utc", "segments", "avg_latency_s", "median_latency_s", "by_ticket_type")}
    tickets = [{k: v for k, v in r.items() if k != "latency_s"} for r in results["tickets"]]
    return metrics, tickets


def test_resume_finishes_the_run_with_the_same_format(monkeypatch, tmp_path):
    output = tmp_path / "resumed.json"
    partial = Path(str(output) + ".partial.json")

    # 1. The daily quota runs out at the 4th ticket: clean stop, partial file, no results file.
    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, output, stop_at=TICKETS[3]["id"])
    assert stop.value.code == 2
    assert not output.exists() and partial.exists()
    saved = json.loads(partial.read_text(encoding="utf-8"))
    assert [r["id"] for r in saved["tickets"]] == [t["id"] for t in TICKETS[:3]]
    assert saved["stopped_at"] == TICKETS[3]["id"]

    # 2. Resume: only the remaining tickets run, the partial file is removed.
    seen = []
    run(monkeypatch, output, "--resume", seen=seen)
    assert seen == [t["id"] for t in TICKETS[3:]]
    assert output.exists() and not partial.exists()
    resumed = json.loads(output.read_text(encoding="utf-8"))
    assert [r["id"] for r in resumed["tickets"]] == [t["id"] for t in TICKETS]
    segments = resumed["metrics"]["segments"]
    assert [s["tickets"] for s in segments] == [3, 3]
    assert segments[1]["first_ticket"] == TICKETS[3]["id"] and "stopped_because" in segments[0]

    # 3. Same format and same results as one uninterrupted run with the same settings.
    straight_output = tmp_path / "straight.json"
    run(monkeypatch, straight_output)
    straight = json.loads(straight_output.read_text(encoding="utf-8"))
    assert len(straight["metrics"]["segments"]) == 1
    assert shape(resumed["metrics"]).keys() == shape(straight["metrics"]).keys()
    assert shape(resumed["tickets"]) == shape(straight["tickets"])
    assert strip_times(resumed) == strip_times(straight)


@pytest.mark.parametrize("changed", [["--prompt", "short"], ["--no-cache"], ["--routing"]])
def test_resume_refused_when_settings_differ(monkeypatch, tmp_path, changed):
    output = tmp_path / "r.json"
    with pytest.raises(SystemExit):
        run(monkeypatch, output, stop_at=TICKETS[2]["id"])
    partial_before = Path(str(output) + ".partial.json").read_text(encoding="utf-8")

    with pytest.raises(SystemExit) as refused:
        run(monkeypatch, output, "--resume", *changed)  # later options override the defaults in run()
    assert "settings differ" in str(refused.value.code)
    assert Path(str(output) + ".partial.json").read_text(encoding="utf-8") == partial_before
    assert not output.exists()


def test_resume_refused_when_model_differs(monkeypatch, tmp_path):
    output = tmp_path / "r.json"
    with pytest.raises(SystemExit):
        run(monkeypatch, output, stop_at=TICKETS[2]["id"])
    monkeypatch.setattr(evaluate.config, "MODEL", "openai/gpt-oss-20b")
    with pytest.raises(SystemExit) as refused:
        run(monkeypatch, output, "--resume")
    assert "model" in str(refused.value.code)


def test_resume_without_partial_file_is_refused(monkeypatch, tmp_path):
    with pytest.raises(SystemExit) as refused:
        run(monkeypatch, tmp_path / "none.json", "--resume")
    assert "no partial run" in str(refused.value.code)


def test_new_run_refuses_to_overwrite_a_partial_run(monkeypatch, tmp_path):
    output = tmp_path / "r.json"
    with pytest.raises(SystemExit):
        run(monkeypatch, output, stop_at=TICKETS[2]["id"])
    with pytest.raises(SystemExit) as refused:
        run(monkeypatch, output)
    assert "Use --resume" in str(refused.value.code)
