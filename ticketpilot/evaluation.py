"""Evaluation metrics, kept separate from the script so they can be unit-tested."""

import statistics

METRIC_KEYS = ("category_ok", "priority_ok", "needs_human_ok", "tools_ok")


def compare(expected: dict, result: dict, tools_called: list) -> dict:
    """Compare one agent output with its label. Returns one boolean per metric."""
    return {
        "category_ok": result["category"] == expected["category"],
        "priority_ok": result["priority"] == expected["priority"],
        "needs_human_ok": result["needs_human"] == expected["needs_human"],
        # Same SET of tools: order and repeated calls (e.g. a retry) are ignored.
        "tools_ok": set(tools_called) == set(expected["expected_tools"]),
    }


def summarize(rows: list) -> dict:
    """Aggregate per-ticket rows (from compare + latency + cost) into the final metrics."""
    n = len(rows)
    if n == 0:
        return {}

    def rate(key):
        return round(sum(row[key] for row in rows) / n, 3)

    return {
        "tickets": n,
        "category_accuracy": rate("category_ok"),
        "priority_accuracy": rate("priority_ok"),
        "tool_call_accuracy": rate("tools_ok"),
        "handoff_accuracy": rate("needs_human_ok"),
        # A ticket is fully correct only if all four checks pass.
        "fully_correct": round(sum(all(row[k] for k in METRIC_KEYS) for row in rows) / n, 3),
        "avg_latency_s": round(sum(row["latency_s"] for row in rows) / n, 2),
        "median_latency_s": round(statistics.median(row["latency_s"] for row in rows), 2),
        "avg_cost_usd": round(sum(row["cost_usd"] for row in rows) / n, 6),
        "avg_tokens": round(sum(row["tokens"] for row in rows) / n),
    }
