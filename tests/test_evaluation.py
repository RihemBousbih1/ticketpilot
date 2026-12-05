from ticketpilot.evaluation import compare, summarize


def test_compare_ignores_tool_order_and_duplicates():
    expected = {"category": "stock_issue", "priority": "low", "needs_human": False,
                "expected_tools": ["get_machine_status", "get_stock"]}
    result = {"category": "stock_issue", "priority": "medium", "needs_human": False}
    row = compare(expected, result, ["get_stock", "get_machine_status", "get_stock"])
    assert row == {"category_ok": True, "priority_ok": False, "needs_human_ok": True, "tools_ok": True}


def test_summarize_averages():
    rows = [
        {"category_ok": True, "priority_ok": True, "needs_human_ok": True, "tools_ok": False,
         "latency_s": 1.0, "cost_usd": 0.001, "tokens": 1000},
        {"category_ok": False, "priority_ok": True, "needs_human_ok": False, "tools_ok": False,
         "latency_s": 3.0, "cost_usd": 0.003, "tokens": 3000},
    ]
    m = summarize(rows)
    assert m["category_accuracy"] == 0.5 and m["priority_accuracy"] == 1.0
    assert m["tool_call_accuracy"] == 0.0 and m["avg_latency_s"] == 2.0
    assert m["avg_cost_usd"] == 0.002 and m["avg_tokens"] == 2000
