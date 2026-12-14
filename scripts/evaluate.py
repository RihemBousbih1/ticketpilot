"""Run the agent on the labeled synthetic tickets and compute the metrics.

Usage: python scripts/evaluate.py [--sleep 15] [--limit N] [--output eval/results_v3.json]
                                  [--prompt short|short_a|v2] [--cache|--no-cache] [--routing|--no-routing]
                                  [--resume]
Needs GROQ_API_KEY and a seeded database. Writes the results to --output (default eval/results.json).
The --prompt/--cache/--routing options override config.py, to measure each v3 optimization alone.

If the Groq daily quota runs out, the run stops and saves the finished tickets to
<output>.partial.json. Run the same command again with --resume to finish the remaining tickets:
the settings must be identical, and the final file has the same format as an uninterrupted run
(its "segments" list shows when each part ran). Re-seed the database before resuming, so the
remaining tickets see the same relative data (telemetry ages, expiry dates) as in one go.
"""

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import groq

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # make "ticketpilot" importable

from ticketpilot import agent, config, router  # noqa: E402
from ticketpilot.evaluation import METRIC_KEYS, compare, summarize  # noqa: E402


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


# Infrastructure failures are not model errors: the ticket is retried after a pause.
RATE_LIMIT_PAUSE_S = 60
MAX_INFRA_RETRIES = 3


def is_daily_quota(error) -> bool:
    """True for a Groq 429 caused by the DAILY quota: retrying today will not help."""
    text = str(error).lower()
    return "per day" in text and ("tpd" in text or "rpd" in text or "tokens" in text or "requests" in text)


class RunInterrupted(Exception):
    """The run cannot go on now (daily quota exhausted, or rate limit still hit after retries).
    The finished tickets are saved and the run can be resumed later with --resume."""


class QuotaExhausted(RunInterrupted):
    """Raised when the Groq daily quota runs out in the middle of a run."""


# Settings that must be identical for --resume to continue a run.
RESUME_KEYS = ("prompt_version", "use_cache", "routing", "model", "small_model", "prompt_sha256",
               "reasoning_effort", "sleep_s", "groq_tier", "limit")


def settings_differences(saved: dict, current: dict) -> list:
    """Return a description of every resume setting that differs (empty list = same settings)."""
    return [f"{key}: partial={saved.get(key)!r}, now={current.get(key)!r}"
            for key in RESUME_KEYS if saved.get(key) != current.get(key)]


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_ticket(ticket: dict, variant: dict, retry_counter) -> tuple:
    """Triage one ticket. Rate limits (429) and connection errors are retried after a pause and
    never counted as model errors. Returns (outcome, latency_s, infra_retries).
    Raises QuotaExhausted on a daily-quota 429. Other exceptions propagate (counted as crashes).
    """
    infra_retries = 0
    while True:
        retry_counter.reset()
        start = time.perf_counter()  # restarted on each attempt: the pause is not latency
        try:
            outcome = agent.triage(ticket["text"], **variant)
            return outcome, time.perf_counter() - start, infra_retries
        except (groq.RateLimitError, groq.APIConnectionError) as error:
            if isinstance(error, groq.RateLimitError) and is_daily_quota(error):
                raise QuotaExhausted(str(error)) from error
            infra_retries += 1
            if infra_retries > MAX_INFRA_RETRIES:
                # Still blocked by the infrastructure: stop in a resumable state, not a model error.
                raise RunInterrupted(f"{type(error).__name__} after {MAX_INFRA_RETRIES} retries: {error}") from error
            print(f"    {ticket['id']}: {type(error).__name__}, not a model error, "
                  f"retry {infra_retries}/{MAX_INFRA_RETRIES} in {RATE_LIMIT_PAUSE_S}s", flush=True)
            time.sleep(RATE_LIMIT_PAUSE_S)


def main(argv=None):
    parser = argparse.ArgumentParser()
    # A pause between tickets keeps us under the Groq free-tier tokens-per-minute limit.
    parser.add_argument("--sleep", type=float, default=8.0, help="seconds between tickets")
    parser.add_argument("--limit", type=int, default=None, help="only run the first N tickets")
    parser.add_argument("--output", default="eval/results.json", help="where to write the results")
    parser.add_argument("--prompt", choices=["short", "short_a", "v2"], default=config.PROMPT_VERSION)
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=config.TOOL_CACHE)
    parser.add_argument("--routing", action=argparse.BooleanOptionalAction, default=config.ROUTING)
    parser.add_argument("--groq-tier", default="free", help="Groq plan used for the run, recorded as-is")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted run from <output>.partial.json (same settings required)")
    args = parser.parse_args(argv)
    variant = {"prompt_version": args.prompt, "use_cache": args.cache, "routing": args.routing}
    # Fingerprint of the exact system prompt, so runs can be checked to use the same text.
    prompt_sha256 = hashlib.sha256(agent.PROMPTS[args.prompt].encode("utf-8")).hexdigest()[:16]
    settings = {**variant, "model": config.MODEL, "small_model": config.SMALL_MODEL if args.routing else None,
                "prompt_sha256": prompt_sha256, "reasoning_effort": config.REASONING_EFFORT,
                "sleep_s": args.sleep, "groq_tier": args.groq_tier, "limit": args.limit}
    output_path = ROOT / args.output
    partial_path = ROOT / (args.output + ".partial.json")
    print("variant:", variant, "prompt_sha256:", prompt_sha256, flush=True)

    lines = (ROOT / "eval" / "tickets.jsonl").read_text(encoding="utf-8").splitlines()
    tickets = [json.loads(line) for line in lines if line.strip()][: args.limit]

    rows, segments = [], []
    if args.resume:
        if not partial_path.exists():
            sys.exit(f"--resume: no partial run found at {partial_path}")
        saved = json.loads(partial_path.read_text(encoding="utf-8"))
        differences = settings_differences(saved["settings"], settings)
        if differences:
            sys.exit("--resume refused, the settings differ from the partial run:\n  " + "\n  ".join(differences))
        rows, segments = saved["tickets"], saved["segments"]
        done_ids = [row["id"] for row in rows]
        if done_ids != [t["id"] for t in tickets[: len(done_ids)]]:
            sys.exit("--resume refused: the finished tickets do not match the start of the ticket file.")
        print(f"resuming after {len(rows)}/{len(tickets)} tickets (stopped at {saved['stopped_at']})", flush=True)
    elif partial_path.exists():
        sys.exit(f"A partial run exists at {partial_path}. Use --resume to finish it, or delete it to start over.")

    segment = {"started_at_utc": now_utc(), "first_ticket": None, "tickets": 0}
    segments.append(segment)

    retry_counter = RetryCounter()
    sdk_logger = logging.getLogger("groq")
    sdk_logger.setLevel(logging.INFO)
    sdk_logger.addHandler(retry_counter)
    try:
        run_tickets(tickets, rows, segment, variant, retry_counter, args.sleep)
    except RunInterrupted as error:
        segment.update({"ended_at_utc": now_utc(), "stopped_because": str(error)})
        partial_path.write_text(json.dumps({"settings": settings, "segments": segments, "stopped_at":
                                            tickets[len(rows)]["id"], "error": str(error), "tickets": rows},
                                           indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"RUN INTERRUPTED at {tickets[len(rows)]['id']} after {len(rows)}/{len(tickets)} tickets: {error}\n"
              f"Nothing written to {args.output}. Progress saved in {partial_path.name}; "
              f"re-seed the database, then run the same command with --resume.", flush=True)
        sys.exit(2)
    finally:
        sdk_logger.removeHandler(retry_counter)
    segment["ended_at_utc"] = now_utc()

    metrics = summarize(rows)
    metrics["model"] = config.MODEL
    metrics["variant"] = variant
    metrics["prompt_sha256"] = prompt_sha256
    metrics["started_at_utc"] = segments[0]["started_at_utc"]
    metrics["groq_tier"] = args.groq_tier
    metrics["sleep_s"] = args.sleep
    metrics["reasoning_effort"] = config.REASONING_EFFORT
    metrics["crashed_tickets"] = sum(1 for r in rows if "error" in r)
    metrics["tickets_retried_after_rate_limit"] = sum(1 for r in rows if r.get("infra_retries"))
    # One segment for an uninterrupted run; more if it was resumed after a quota stop.
    metrics["segments"] = segments
    if args.routing:
        metrics["small_model"] = config.SMALL_MODEL
    # Same metrics per ticket type, to see where routing helps or hurts.
    metrics["by_ticket_type"] = {
        kind: summarize([r for r in rows if r.get("ticket_type") == kind]) for kind in ("simple", "complex")
    }
    output = {"metrics": metrics, "tickets": rows}
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    if partial_path.exists():
        partial_path.unlink()  # the run is complete: the partial file must not be resumed again
    print(json.dumps(metrics, indent=2), flush=True)


def run_tickets(tickets: list, rows: list, segment: dict, variant: dict, retry_counter, sleep_s: float) -> None:
    """Triage every ticket not yet in `rows`, appending one row per ticket. Raises RunInterrupted."""
    for i in range(len(rows), len(tickets)):
        ticket = tickets[i]
        if segment["first_ticket"] is None:
            segment["first_ticket"] = ticket["id"]
        start = time.perf_counter()
        try:
            outcome, latency, infra_retries = run_ticket(ticket, variant, retry_counter)
        except RunInterrupted:
            raise
        except Exception as error:  # count a crash as a wrong answer on every metric
            print(f"[{i + 1}/{len(tickets)}] {ticket['id']} ERROR {error!r}")
            rows.append({"id": ticket["id"], "error": repr(error), "category_ok": False,
                         "ticket_type": router.ticket_type(ticket["text"]),
                         "priority_ok": False, "needs_human_ok": False, "tools_ok": False,
                         "latency_s": time.perf_counter() - start, "cost_usd": 0.0, "tokens": 0})
            segment["tickets"] += 1
            continue

        result, meta = outcome["result"], outcome["meta"]
        row = {"id": ticket["id"], "lang": ticket["lang"], **compare(ticket, result, meta["tools_called"])}
        row.update({
            "latency_s": round(latency, 2),
            "cost_usd": config.estimate_cost(meta["prompt_tokens"], meta["completion_tokens"], meta["model"]),
            "tokens": meta["prompt_tokens"] + meta["completion_tokens"],
            # Where the time went: LLM round trips, recovered errors, SDK waits.
            "llm_calls": meta["llm_calls"],
            "recovered_errors": meta["recovered_errors"],
            "final_answer_reminder": meta["final_answer_reminder"],
            "model": meta["model"],
            "ticket_type": meta["ticket_type"],
            "cache_hits": meta["cache_hits"],
            "llm_time_ms": meta["llm_time_ms"],
            "tool_time_ms": meta["tool_time_ms"],
            "sdk_retries": retry_counter.retries,
            "sdk_retry_wait_s": round(retry_counter.wait_s, 2),
            "infra_retries": infra_retries,  # whole-ticket retries after a 429 or connection error
            "expected": {k: ticket[k] for k in ("category", "priority", "needs_human", "expected_tools")},
            "got": {**result, "tools_called": meta["tools_called"]},
        })
        rows.append(row)
        segment["tickets"] += 1
        misses = [k for k in METRIC_KEYS if not row[k]]
        print(f"[{i + 1}/{len(tickets)}] {ticket['id']} {meta['model']} {latency:.1f}s calls={meta['llm_calls']} "
              f"retries={retry_counter.retries} wait={retry_counter.wait_s:.1f}s "
              + ("OK" if not misses else "MISS " + ",".join(misses)))
        if i + 1 < len(tickets):
            time.sleep(sleep_s)


if __name__ == "__main__":
    main()
