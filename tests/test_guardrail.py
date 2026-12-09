"""Guardrail: create_intervention is refused for a machine that the ticket does not name.

Found in the v3 routing run: on "Rupture de sandwichs à Nantes" (no machine ID), the small model
created an intervention on FR-201, a fridge in Paris. These tests replay that case offline.
"""

import json

import pytest

from tests.conftest import FakeLLM, llm_response, tool_call
from ticketpilot import agent, tools


def final(category="stock_issue", priority="medium", needs_human=False, confidence=0.9):
    return json.dumps({"category": category, "priority": priority, "summary": "test",
                       "needs_human": needs_human, "confidence": confidence})


def intervention_then_answer(machine_id):
    return FakeLLM([
        llm_response(tool_calls=[tool_call("create_intervention",
                                           {"machine_id": machine_id, "priority": "medium", "reason": "x"})]),
        llm_response(content=final()),
    ])


def test_machine_ids_in_text_are_normalized():
    assert tools.machine_ids_in_text("vm 102 et FR201, puis VM-103.") == {"VM-102", "FR-201", "VM-103"}
    assert tools.machine_ids_in_text("Rupture de sandwichs à Nantes") == set()
    assert tools.normalize_machine_id(" fr 201 ") == "FR-201"


# Every combination of the v3 options: the guardrail must hold in all of them.
OPTIONS = [dict(prompt_version=p, use_cache=c, routing=r)
           for p in ("v2", "short", "short_a") for c in (True, False) for r in (True, False)]


@pytest.mark.parametrize("options", OPTIONS)
def test_intervention_refused_when_ticket_names_no_machine(fake_db, options):
    # The T25 case: confident answer, needs_human false, but the machine comes from nowhere.
    llm = intervention_then_answer("FR-201")
    outcome = agent.triage("Rupture de sandwichs à Nantes", client=llm, **options)

    assert fake_db == []  # nothing written
    tool_message = llm.requests[1]["messages"][-1]
    assert tool_message["role"] == "tool" and "is not named in the ticket" in tool_message["content"]
    assert not any("created intervention" in a for a in outcome["result"]["actions_taken"])
    assert outcome["result"]["needs_human"] is True  # refused intervention -> always a human


@pytest.mark.parametrize("options", OPTIONS)
def test_intervention_refused_for_another_machine_than_the_one_named(fake_db, options):
    llm = intervention_then_answer("FR-201")
    outcome = agent.triage("VM-102 shows an error", client=llm, **options)
    assert fake_db == []
    assert outcome["result"]["needs_human"] is True
    assert "machines named: VM-102" in llm.requests[1]["messages"][-1]["content"]


def test_intervention_allowed_on_the_machine_named_in_any_spelling(fake_db):
    llm = intervention_then_answer("VM-102")
    outcome = agent.triage("le distributeur vm 102 ne marche plus", client=llm)
    assert fake_db == [{"machine_id": "VM-102", "priority": "medium", "reason": "x"}]
    assert any("created intervention #1 on VM-102" in a for a in outcome["result"]["actions_taken"])


def test_run_tool_refuses_by_default_without_ticket_machines(fake_db):
    # A caller that forgets to pass the ticket's machines must refuse, not allow.
    pending = []
    result = agent._run_tool("create_intervention",
                             json.dumps({"machine_id": "VM-102", "priority": "high", "reason": "x"}), [], pending)
    assert "error" in result and pending == []


def test_refused_intervention_forces_human_handoff(fake_db):
    # Medium-priority stock ticket, the model is confident and says no human is needed,
    # but its intervention was refused: the ticket must go to a human, nothing is written.
    llm = intervention_then_answer("FR-201")
    outcome = agent.triage("Rupture de sandwichs à Nantes", client=llm)
    result = outcome["result"]

    assert result["priority"] == "medium"
    assert result["needs_human"] is True
    assert fake_db == []
    assert outcome["meta"]["handoff_reason"] == "intervention refused by guardrail"
    assert "handed off to a human: intervention refused by guardrail" in result["actions_taken"]


def test_no_handoff_reason_when_nothing_was_refused(fake_db):
    outcome = agent.triage("VM-102 shows an error", client=intervention_then_answer("VM-102"))
    assert outcome["result"]["needs_human"] is False
    assert outcome["meta"]["handoff_reason"] is None
    assert len(fake_db) == 1
