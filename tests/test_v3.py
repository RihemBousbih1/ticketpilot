"""v3 optimizations, tested offline: short prompt, tool cache, model routing, new metrics."""

import json

from tests.conftest import FakeLLM, llm_response, tool_call
from ticketpilot import agent, config, db, router
from ticketpilot.evaluation import summarize


def final(category="machine_fault", priority="high", needs_human=False, confidence=0.9):
    return json.dumps({"category": category, "priority": priority, "summary": "test",
                       "needs_human": needs_human, "confidence": confidence})


def count_calls(monkeypatch, name):
    """Wrap a (faked) db function to count how often the database is really queried."""
    calls = []
    original = getattr(db, name)

    def wrapper(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(db, name, wrapper)
    return calls


# --- short prompt -------------------------------------------------------------------

def test_short_prompt_is_shorter_and_keeps_every_rule():
    short, v2 = agent.SYSTEM_PROMPT_SHORT, agent.SYSTEM_PROMPT_V2
    assert len(short) < 0.9 * len(v2)
    for must_keep in ["machine_fault", "temperature_issue", "stock_issue", "payment_issue", "out_of_scope",
                      "get_machine_status", "get_stock", "create_intervention", "submit_triage",
                      "maintenance", "above 8", "expired", "Never decide that the customer is wrong"]:
        assert must_keep in short


def test_short_prompt_keeps_v2_tool_rules_word_for_word():
    # Step A showed that rewording these rules lowers quality (see README).
    v2 = agent.SYSTEM_PROMPT_V2
    rules = v2[v2.index("Golden rule:"):v2.index("\n\nPriority:")]
    assert rules in agent.SYSTEM_PROMPT_SHORT


def test_prompt_version_selects_system_prompt(fake_db):
    for version, expected in [("short", agent.SYSTEM_PROMPT_SHORT), ("v2", agent.SYSTEM_PROMPT_V2)]:
        llm = FakeLLM([llm_response(content=final())])
        agent.triage("VM-102 is broken", client=llm, prompt_version=version)
        assert llm.requests[0]["messages"][0]["content"] == expected


# --- tool cache -----------------------------------------------------------------------

def repeated_lookups():
    return FakeLLM([
        llm_response(tool_calls=[tool_call("get_machine_status", {"machine_id": "VM-102"}, "a")]),
        llm_response(tool_calls=[tool_call("get_machine_status", {"machine_id": "vm-102 "}, "b")]),
        llm_response(tool_calls=[tool_call("create_intervention",
                                           {"machine_id": "VM-102", "priority": "high", "reason": "E42"})]),
        llm_response(content=final()),
    ])


def test_cache_reuses_identical_lookups_within_one_ticket(fake_db, monkeypatch):
    calls = count_calls(monkeypatch, "get_machine")
    llm = repeated_lookups()
    outcome = agent.triage("VM-102 is broken", client=llm, use_cache=True)

    assert len(calls) == 1                      # 2 status lookups + 1 intervention check, 1 query
    assert outcome["meta"]["cache_hits"] == 2
    # The model still receives the full result both times: only the database work is saved.
    tool_messages = [m for m in llm.requests[3]["messages"] if m["role"] == "tool"]
    assert tool_messages[0]["content"] == tool_messages[1]["content"]
    assert fake_db[0]["machine_id"] == "VM-102"  # intervention still created


def test_without_cache_every_lookup_hits_the_database(fake_db, monkeypatch):
    calls = count_calls(monkeypatch, "get_machine")
    outcome = agent.triage("VM-102 is broken", client=repeated_lookups(), use_cache=False)
    assert len(calls) == 3
    assert outcome["meta"]["cache_hits"] == 0


def test_cache_does_not_survive_between_tickets(fake_db, monkeypatch):
    calls = count_calls(monkeypatch, "get_machine")
    for _ in range(2):
        llm = FakeLLM([llm_response(tool_calls=[tool_call("get_machine_status", {"machine_id": "VM-102"})]),
                       llm_response(content=final())])
        agent.triage("VM-102 is broken", client=llm, use_cache=True)
    assert len(calls) == 2


def test_cache_keeps_different_stock_lookups_apart(fake_db, monkeypatch):
    calls = count_calls(monkeypatch, "get_stock")
    llm = FakeLLM([
        llm_response(tool_calls=[tool_call("get_stock", {"site": "Paris-La-Defense", "product": "salad"}, "a"),
                                 tool_call("get_stock", {"site": "Paris-La-Defense", "product": "cola"}, "b"),
                                 tool_call("get_stock", {"site": "paris-la-defense", "product": "Salad"}, "c")]),
        llm_response(content=final(category="stock_issue", priority="medium")),
    ])
    outcome = agent.triage("salads?", client=llm, use_cache=True)
    assert len(calls) == 2 and outcome["meta"]["cache_hits"] == 1


# --- routing ----------------------------------------------------------------------------

def test_ticket_type_depends_on_machine_id():
    for text in ["VM-102 is broken", "le frigo fr-202 est chaud", "VM 104 frozen", "FR205 bips"]:
        assert router.ticket_type(text) == "complex"
    for text in ["Is there yogurt at Nantes?", "Write me a poem", "Le frigo de Lille est chaud", ""]:
        assert router.ticket_type(text) == "simple"


def test_routing_sends_only_simple_tickets_to_small_model(fake_db):
    for text, expected_model in [("Is there yogurt at Nantes?", config.SMALL_MODEL),
                                 ("VM-102 is broken", config.MODEL)]:
        llm = FakeLLM([llm_response(content=final())])
        outcome = agent.triage(text, client=llm, routing=True)
        assert llm.requests[0]["model"] == expected_model
        assert outcome["meta"]["model"] == expected_model


def test_without_routing_every_ticket_uses_main_model(fake_db):
    llm = FakeLLM([llm_response(content=final())])
    outcome = agent.triage("Is there yogurt at Nantes?", client=llm, routing=False)
    assert llm.requests[0]["model"] == config.MODEL and outcome["meta"]["ticket_type"] == "simple"


def test_cost_uses_the_price_of_the_model_that_ran():
    big = config.estimate_cost(1_000_000, 1_000_000, config.MODEL)
    small = config.estimate_cost(1_000_000, 1_000_000, config.SMALL_MODEL)
    assert big == config.PRICE_INPUT_PER_M + config.PRICE_OUTPUT_PER_M
    assert small == config.SMALL_PRICE_INPUT_PER_M + config.SMALL_PRICE_OUTPUT_PER_M
    assert config.estimate_cost(1_000_000, 1_000_000) == big  # default: main model


# --- metrics ----------------------------------------------------------------------------

def test_summarize_fully_correct_and_median():
    ok = {"category_ok": True, "priority_ok": True, "needs_human_ok": True, "tools_ok": True}
    rows = [{**ok, "latency_s": 1.0, "cost_usd": 0, "tokens": 0},
            {**ok, "latency_s": 2.0, "cost_usd": 0, "tokens": 0},
            {**ok, "tools_ok": False, "latency_s": 9.0, "cost_usd": 0, "tokens": 0}]
    m = summarize(rows)
    assert m["fully_correct"] == 0.667 and m["median_latency_s"] == 2.0 and m["avg_latency_s"] == 4.0
