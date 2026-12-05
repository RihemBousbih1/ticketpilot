"""Run the agent on the labeled synthetic tickets and compute the metrics.

Usage: python scripts/evaluate.py [--sleep 15] [--limit N] [--output eval/results_v2.json]
Needs GROQ_API_KEY and a seeded database. Writes the results to --output (default eval/results.json).
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # make "ticketpilot" importable

from ticketpilot import agent, config  # noqa: E402
from ticketpilot.evaluation import compare, summarize  # noqa: E402


class RetryCounter(logging.Handler):
    """Counts the automatic retries of the Groq SDK (rate limits 429, server errors).

    The SDK logs "Retrying request to <url> in <seconds> seconds" before each wait,
    so we can tell how much of a ticket's latency was spent waiting.
    """

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.reset()

    def reset(self):
        self.retries, self.wait_s = 0, 0.0

    def emit(self, record):
        if record.getMessage().startswith("Retrying request"):
            self.retries += 1
            self.wait_s += float(record.args[1])  # args = (url, seconds)


def main():
    parser = argparse.ArgumentParser()
    # A pause between tickets keeps us under the Groq free-tier tokens-per-minute limit.
    parser.add_argument("--sleep", type=float, default=8.0, help="seconds between tickets")
    parser.add_argument("--limit", type=int, default=None, help="only run the first N tickets")
    parser.add_argument("--output", default="eval/results.json", help="where to write the results")
    args = parser.parse_args()

    retry_counter = RetryCounter()
    sdk_logger = logging.getLogger("groq")
    sdk_logger.setLevel(logging.INFO)
    sdk_logger.addHandler(retry_counter)

    lines = (ROOT / "eval" / "tickets.jsonl").read_text(encoding="utf-8").splitlines()
    tickets = [json.loads(line) for line in lines if line.strip()][: args.limit]

    rows = []
    for i, ticket in enumerate(tickets, 1):
        retry_counter.reset()
        start = time.perf_counter()
        try:
            outcome = agent.triage(ticket["text"])
        except Exception as error:  # count a crash as a wrong answer on every metric
            print(f"[{i}/{len(tickets)}] {ticket['id']} ERROR {error!r}")
            rows.append({"id": ticket["id"], "error": repr(error), "category_ok": False,
                         "priority_ok": False, "needs_human_ok": False, "tools_ok": False,
                         "latency_s": time.perf_counter() - start, "cost_usd": 0.0, "tokens": 0})
            continue
        latency = time.perf_counter() - start

        result, meta = outcome["result"], outcome["meta"]
        row = {"id": ticket["id"], "lang": ticket["lang"], **compare(ticket, result, meta["tools_called"])}
        row.update({
            "latency_s": round(latency, 2),
            "cost_usd": config.estimate_cost(meta["prompt_tokens"], meta["completion_tokens"]),
            "tokens": meta["prompt_tokens"] + meta["completion_tokens"],
            # Where the time went: LLM round trips, recovered errors, SDK waits.
            "llm_calls": meta["llm_calls"],
            "recovered_errors": meta["recovered_errors"],
            "final_answer_reminder": meta["final_answer_reminder"],
            "sdk_retries": retry_counter.retries,
            "sdk_retry_wait_s": round(retry_counter.wait_s, 2),
            "expected": {k: ticket[k] for k in ("category", "priority", "needs_human", "expected_tools")},
            "got": {**result, "tools_called": meta["tools_called"]},
        })
        rows.append(row)
        misses = [k for k in ("category_ok", "priority_ok", "needs_human_ok", "tools_ok") if not row[k]]
        print(f"[{i}/{len(tickets)}] {ticket['id']} {latency:.1f}s calls={meta['llm_calls']} "
              f"retries={retry_counter.retries} wait={retry_counter.wait_s:.1f}s "
              + ("OK" if not misses else "MISS " + ",".join(misses)))
        if i < len(tickets):
            time.sleep(args.sleep)

    metrics = summarize(rows)
    metrics["model"] = config.MODEL
    output = {"metrics": metrics, "tickets": rows}
    (ROOT / args.output).write_text(json.dumps(output, indent=2, ensure_ascii=False, default=str),
                                                encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
