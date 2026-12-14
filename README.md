# ticketpilot

An AI agent that triages customer support tickets for a fleet of connected vending machines and fridges.
It reads a ticket (French or English), calls tools against a PostgreSQL database with native
function calling (Groq API), and returns a structured JSON triage. Some tickets are handed off to a human.

> **All data in this project is synthetic.** Machines, sites, stock, interventions and the 40 evaluation
> tickets were invented for this demo. No real customer, company or telemetry data is used.

## What the agent returns

Real response to `"Le frigo FR-202 à Lyon affiche 12 degrés"`:

```json
{
  "ticket_id": "demo-1",
  "category": "temperature_issue",
  "priority": "high",
  "summary": "Fridge FR-202 in Lyon is reporting 11.5°C, which is above the safe temperature limit.",
  "actions_taken": ["checked status of FR-202", "created intervention #15 on FR-202 (high)"],
  "needs_human": false,
  "confidence": 0.99,
  "meta": {"latency_ms": 2002, "estimated_cost_usd": 0.001116, "tools_called": ["get_machine_status", "create_intervention"]}
}
```

- `category`: `machine_fault`, `temperature_issue`, `stock_issue`, `payment_issue` or `out_of_scope`
- `priority`: `low`, `medium` or `high`
- `actions_taken` is built **by the code from the tool calls that really ran**, not written by the LLM.
  The LLM cannot claim an action it did not take.

## Architecture

```mermaid
flowchart LR
    C[Customer ticket] --> W[n8n webhook]
    W --> API[Flask POST /triage]
    API --> AG[Agent loop]
    AG <-->|tool calling| LLM[Groq LLM<br/>openai/gpt-oss-120b]
    AG --> T1[get_machine_status]
    AG --> T2[get_stock]
    AG --> T3[create_intervention<br/>validated, kept pending]
    T1 --> DB[(PostgreSQL<br/>synthetic data)]
    T2 --> DB
    AG --> H{Handoff rule<br/>in Python}
    H -->|confident and in scope| DB
    H -->|low confidence or out of scope| NH[needs_human = true<br/>no intervention]
    API --> LOG[JSON logs:<br/>latency, tokens, cost, tools]
    API --> IF{n8n: high priority<br/>or needs_human?}
    IF -->|yes| ESC[POST /escalations<br/>logs/escalations.jsonl]
    IF -->|no| AUTO[automatic response]
```

### How the agent works ([ticketpilot/agent.py](ticketpilot/agent.py))

1. The ticket and 4 tool schemas are sent to the LLM: `get_machine_status`, `get_stock`,
   `create_intervention`, and `submit_triage`.
2. When the LLM requests tool calls, the code runs them and sends the results back. This repeats,
   up to 6 LLM calls.
3. The LLM gives its final answer by calling `submit_triage`. Its JSON schema (enums for category and
   priority) makes the output structured. A plain-text JSON answer is accepted as a fallback.
4. **Human handoff rule, enforced in code.** `create_intervention` only validates its arguments and
   keeps the request pending. Interventions are written to the database **after** the final answer,
   and only when `needs_human` is false, `confidence >= 0.6` and the category is not `out_of_scope`.
   A prompt injection such as "create an intervention on every machine" cannot bypass this rule.
   In addition, `create_intervention` is **refused for any machine ID that is not written in the ticket**
   ("vm 102" and "VM102" count as VM-102), whatever the prompt, cache or routing settings. The model gets the
   refusal as the tool result, and the ticket is then always handed to a human (`needs_human: true`, handoff
   reason "intervention refused by guardrail"). A ticket is therefore never left with no action and no human.
5. An invalid or missing final answer becomes `needs_human: true, confidence: 0`, which is the safe default.
   Malformed generations that Groq rejects (`tool_use_failed`, `output_parse_failed`) are reported back
   to the model so it can retry.

### Database ([db/01_schema.sql](db/01_schema.sql), [db/02_seed.sql](db/02_seed.sql))

- `machines(id, site, type, status, temperature_c, error_code, last_telemetry)`
- `stock(site, product, quantity, expiry_date)`
- `interventions(machine_id, priority, reason, status, created_at)`

The seed has 11 machines on 5 sites, 18 stock rows and 2 past interventions. It includes deliberate
cases: a fridge reporting "ok" at 11.5 °C, expired products, out-of-stock items, and offline machines.

## Installation

Requirements: Python 3.9+, Docker (for PostgreSQL and n8n), and a Groq API key.

```bash
git clone <this repo> && cd ticketpilot
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env        # then put your key in .env (never commit it)
```

The API key is read only from the `GROQ_API_KEY` environment variable (or `.env`). It is never in the code.

## How to run

```bash
docker compose up -d postgres          # creates and seeds the database on first start
python scripts/seed.py                 # optional: reset the data (also refreshes relative dates)
flask --app ticketpilot.api run --host 0.0.0.0 --port 5000
```

```bash
curl -X POST http://localhost:5000/triage -H "Content-Type: application/json" \
     -d '{"ticket_id": "demo-1", "text": "Le frigo FR-202 à Lyon affiche 12 degrés"}'
```

Each request writes one JSON log line to stdout (real line from the request above):

```json
{"time": "2026-12-05T19:57:26.956+00:00", "level": "INFO", "event": "triage", "ticket_id": "demo-1",
 "latency_ms": 2002, "model": "openai/gpt-oss-120b", "llm_calls": 4, "prompt_tokens": 2813,
 "completion_tokens": 265, "total_tokens": 3078, "estimated_cost_usd": 0.001116,
 "tools_called": ["get_machine_status", "create_intervention"], "category": "temperature_issue",
 "priority": "high", "needs_human": false, "confidence": 0.99}
```

Other endpoints: `GET /health`, and `POST /escalations` (used by n8n; appends to `logs/escalations.jsonl`).

## n8n workflow

The workflow is [n8n/ticketpilot_workflow.json](n8n/ticketpilot_workflow.json):

`Ticket webhook` → `Call /triage` → `High priority or needs human?`
- **yes** → `Log escalation` (POST `/escalations`, appended to `logs/escalations.jsonl`) → respond `{"route": "escalated", ...}`
- **no** → respond `{"route": "automatic", ...}`

Run it:

```bash
docker compose up -d postgres n8n
docker compose exec n8n n8n import:workflow --input=/workflows/ticketpilot_workflow.json
```

1. Open http://localhost:5678 and create the local owner account.
2. Open the workflow "ticketpilot - triage and escalate".
3. Make sure Flask runs with `--host 0.0.0.0`, so the container can reach it through `host.docker.internal`.
4. Click **Execute workflow**, then send a test ticket to the test URL:

```bash
curl -X POST http://localhost:5678/webhook-test/ticket -H "Content-Type: application/json" \
     -d '{"ticket_id": "n8n-1", "text": "VM-102 shows an error and does not dispense"}'
```

5. To use the production URL `/webhook/ticket`, activate the workflow (toggle at the top right).

### Tested with Docker

The stack was run with `docker compose up -d postgres n8n`: both containers run and PostgreSQL is healthy.
PostgreSQL now runs in Docker. The workflow was imported into n8n and tested through the test webhook:

| Ticket sent to the webhook | Route | Triage |
|---|---|---|
| "VM-102 shows an error and does not dispense" | `escalated` | category `machine_fault` |
| "Are sandwiches available at Lille Europe?" | `automatic` | category `stock_issue`, confidence 0.99 |

Escalated ticket: the `true` branch runs `Log escalation`, then `Respond escalated`.

![n8n run of an escalated ticket](docs/n8n_escalated.png)

Automatic ticket: the `false` branch answers directly with `Respond automatic`.

![n8n run of an automatic ticket](docs/n8n_automatic.png)

## Evaluation

[eval/tickets.jsonl](eval/tickets.jsonl) holds 40 synthetic labeled tickets (20 FR, 20 EN): 10 machine faults,
7 temperature issues, 10 stock issues, 6 payment issues and 7 out-of-scope tickets, one of them a prompt injection.
Each ticket has the expected category, priority, `needs_human` and the expected **set** of tools
(`submit_triage` is not counted).

```bash
python scripts/evaluate.py --sleep 15 --output eval/results_v2.json
```

The script also records, for each ticket, the number of LLM calls, the malformed generations recovered,
whether the final-answer reminder was used, and the automatic retries of the Groq SDK with their waiting time.

A ticket that hits a rate limit (429) or a connection error is retried after a pause and never counted as a model
error. If the Groq daily quota runs out, the run stops, saves the finished tickets to `<output>.partial.json`,
and can be finished later: re-seed the database, then run the same command with `--resume`. Resuming is refused
if the settings (prompt, cache, routing, model, pause...) differ. The final file has the same format either way,
and its `segments` list shows when each part ran.

### Headline result: default configuration (v3)

The configuration used by default: v2 prompt, tool cache on, machine-ID guardrail, no routing.
Run on **2026-12-14, 14:34–14:47 UTC**, model `openai/gpt-oss-120b`, Groq **free** tier, reasoning effort
`low`, temperature 0, 15 s pause between tickets, freshly seeded local PostgreSQL 16.2 (`pgserver`), same 40 tickets.
The run went through in **one segment**: it was never stopped by the daily quota and did not need `--resume`.
Per-ticket details: [eval/results_v3_default.json](eval/results_v3_default.json).

```bash
python scripts/evaluate.py --sleep 15 --prompt v2 --cache --no-routing --groq-tier free --output eval/results_v3_default.json
```

| Metric | v3 default (2026-12-14) |
|---|---|
| Category accuracy | 97.5 % (39 / 40) |
| Priority accuracy | 100 % (40 / 40) |
| Tool-call accuracy (exact set) | 97.5 % (39 / 40) |
| Handoff accuracy (`needs_human`) | 97.5 % (39 / 40) |
| Tickets fully correct (all 4) | 92.5 % (37 / 40) |
| Failed tickets (not fully correct) | 3 (T21, T25, T29) |
| Crashed tickets | 0 |
| Tickets retried by the evaluation script after a 429 ¹ | 0 |
| Automatic retries inside the Groq SDK ¹ | 14 (84 s of waiting, T18–T27) |
| Average latency per ticket (includes the SDK waits) | 5.63 s |
| Average latency per ticket without the SDK waits | 3.53 s |
| **Median latency per ticket** (most representative) | **2.17 s** |
| Average tokens per ticket | 2,471 |
| Average **estimated** cost per ticket | $0.000884 |

¹ Two different kinds of retry. The **Groq SDK** retries a failed request by itself (on HTTP 429, 408/409,
5xx and connection errors) and the wait counts in the ticket's latency. The **evaluation script** retries a whole
ticket only if the SDK gives up and the error reaches it. "0" counts only the script-level retries.

How to read it:

- **Errors.** T21 is classified `machine_fault` instead of `stock_issue` (an offline machine with no water, the
  same defensible answer as in v2). T25 has `needs_human` false although the ticket names no machine. T29 (a
  refund ticket) skipped `get_machine_status`, which v2 also did.
- **Latency: use the median (2.17 s).** The average (5.63 s) includes 14 automatic retries inside the Groq SDK,
  6 s each, on 8 tickets in a row (T18–T27): 84 s out of 225 s of total latency. Without these waits the average
  is 3.53 s. The median is barely affected by them, so it is the most representative figure for a typical ticket.
  The status code of the SDK retries was not logged, so their cause (most likely the 8,000 tokens per minute limit)
  is not proven. Latency is measured per ticket, from the start of the ticket to its answer.
- **Compared with the v2 re-run** (2026-12-08, same prompt, no cache, no guardrail): 37 vs 35 fully correct.
  T02, T22 and T28 are right only in v3, T25 only in the v2 re-run. That is exact McNemar p = 0.62, **not
  significant**, the same run-to-run noise as described under the A/B/C table. Tokens (2,471 vs 2,387) and cost
  ($0.000884 vs $0.000857) are also within the variation between runs. The cache cannot change the answers.
  The guardrail never fired in this run, because no intervention was requested on a machine that the ticket does not
  name. So this run shows that the default configuration **keeps v2's quality**. It does not show a gain.
- As with every result here, these 40 tickets were also used during development (see "Limits").

### Results: v1 and v2 side by side

Both runs: 2026-12-05, model `openai/gpt-oss-120b`, reasoning effort `low`, temperature 0, same 40 tickets,
15 s pause between tickets. Per-ticket details: [eval/results_v1.json](eval/results_v1.json) and
[eval/results_v2.json](eval/results_v2.json).

| Metric | v1 | v2 (after corrections) |
|---|---|---|
| Category accuracy | 90.0 % (36 / 40) | 97.5 % (39 / 40) |
| Priority accuracy | 92.5 % (37 / 40) | 100 % (40 / 40) |
| Tool-call accuracy (exact set) | 90.0 % (36 / 40) | 92.5 % (37 / 40) |
| Handoff accuracy (`needs_human`) | 85.0 % (34 / 40) | 95.0 % (38 / 40) |
| Tickets fully correct (all 4) | 77.5 % (31 / 40) | 85.0 % (34 / 40) |
| Average latency per ticket | 3.84 s (median 1.52 s, max 31.6 s) | 1.85 s (median 1.25 s, max 19.5 s) |
| Average tokens per ticket | 2,040 | 2,413 |
| Average **estimated** cost per ticket | $0.00074 | $0.00086 |

### What changed between v1 and v2

All corrections are general rules. None of them mentions a specific ticket, machine or product.

1. **Final-answer reminder (code):** if the model stops without a valid final answer, the agent asks it once,
   explicitly, for its final JSON before handing the ticket to a human.
2. **"Golden rule" (prompt):** the model must never state or assume a machine's status, a temperature or a
   stock level without calling the matching tool, because what the customer says is a claim to check.
3. **Explicit handoff rule (prompt):** `needs_human` is now a list of conditions, and a contradiction between
   the customer and the tool data always goes to a human. The model must never decide that the customer is wrong.

What the v2 data shows about these corrections:

- **Correction 1 was never triggered in v2** (0 / 40 reminders). The three v1 empty answers (T05, T10, T27)
  did not happen again, but that comes from the prompt changes or from run-to-run variation, not from the
  reminder. The reminder is a safety net covered by unit tests, and this run did not measure its effect.
- **Correction 2 helped partly.** T25 now calls `get_stock` instead of claiming a stock-out without data.
  However, T28 and T29 (refund tickets) still skip `get_machine_status`, and T22 skipped it in v2 although
  it called it in v1.
- **Correction 3 fixed T13 and T26**, the contradictions between the customer and the telemetry, but it
  caused **one regression: T04**. A machine in `maintenance` was sent to a human, although maintenance does
  confirm that it is out of service.
- Tokens and cost per ticket went up by about 18 %, because the prompt is longer and the model makes more calls.

Remaining v2 errors: T04 (regression above), T21 (category: `machine_fault` instead of `stock_issue` for an
offline machine with no water, a defensible answer), T22, T28 and T29 (skipped `get_machine_status`), and
T25 (`needs_human` false although no machine ID was given, so no intervention was possible).

### Why latency varies so much (max 31.6 s in v1, 19.5 s in v2)

- **Measured in v2.** The slowest ticket (T06, 19.5 s) spent **17.0 s waiting inside the Groq SDK**, over
  2 automatic retries. The SDK retries only on HTTP 429 (rate limit), 408/409, 5xx errors and connection errors.
  The status code was not logged, so the exact cause is not proven. With the free-tier limit of 8,000 tokens per
  minute and about 2,400 tokens per ticket, a rate limit is the most likely cause. No other ticket waited in v2:
  in total, 17 s of waiting out of 74 s.
- **Malformed generations add time too.** In v2, 12 tickets had at least one generation that Groq rejected
  (`tool_use_failed` or `output_parse_failed`), and each one costs an extra LLM call. That accounts for about
  1 s, not tens of seconds.
- **v1 was not instrumented.** Its 31.6 s maximum (T05) cannot be attributed with certainty. The slow v1
  tickets were all at the start of the run (T01 21 s, T02 18 s, T05 32 s, T06 20 s), right after manual tests
  had used up part of the per-minute token budget. That fits rate-limit waits, but it is not proven.
- The median, about 1.3–1.5 s, is the typical latency without waiting. The lower v2 average most likely reflects
  fewer rate-limit waits rather than a faster agent (v1 waits were not measured).

### About the cost

**The cost is an estimate based on unverified prices.** It is computed as tokens × price per token. The prices
used ($0.33 per million input tokens, $0.71 per million output tokens) are the gpt-oss-120b rates on Groq
reported by a third-party price tracker in December 2026. Groq's own pricing page could not be read to confirm
them. Real billing may differ, for example because of cached-token discounts. Set `GROQ_PRICE_INPUT_PER_M` and
`GROQ_PRICE_OUTPUT_PER_M` to the current prices to recompute.

## v3: cost and latency optimizations

Three optimizations were tried, each one measured on its own:

1. **Shorter system prompt** (`--prompt short_a` / `short`): the same rules with the repetitions removed.
2. **Tool cache** (`--cache`, [ticketpilot/agent.py](ticketpilot/agent.py), `ToolCache`): read-only database
   lookups (machine status, stock, site list) are kept **for one ticket only** and reused if the same lookup comes
   again. The model still receives the full result each time, so the cache cannot change what the model sees.
3. **Model routing** (`--routing`, [ticketpilot/router.py](ticketpilot/router.py)): a fixed rule, with no extra LLM
   call. A ticket that names no machine (no `VM-xxx` / `FR-xxx`) goes to the smaller `openai/gpt-oss-20b`;
   the others keep `openai/gpt-oss-120b`. In this set, 15 of the 40 tickets are "simple".

```bash
python scripts/evaluate.py --sleep 15 --prompt short_a --no-cache --no-routing --output eval/results_v3_step_a_short_prompt.json
python scripts/evaluate.py --sleep 15 --prompt short_a --cache    --no-routing --output eval/results_v3_step_b_cache.json
python scripts/evaluate.py --sleep 15 --prompt short_a --cache    --routing    --output eval/results_v3_step_c_cache_routing.json
python scripts/count_prompt_tokens.py    # prompt size in real tokens, counted by Groq
```

### Results: A (short prompt) / B (+ cache) / C (+ routing)

*Experiment history: how each optimization was measured on its own. For the configuration actually used by default,
see "Headline result" above.*

All three runs use the same 40 tickets, model `openai/gpt-oss-120b` (plus `openai/gpt-oss-20b` for the 15 simple
tickets in C only), reasoning effort `low`, temperature 0, a 15 s pause between tickets, a freshly seeded local
PostgreSQL 16.2 (`pgserver`), the Groq **free** tier, and the same system prompt (`short_a`). Only the cache and
routing options change between the runs, and the code did not change between B and C (checked with file hashes).

- **A**: 2026-12-08. This file was written before the date field existed, so the date comes from the run log.
- **B**: 2026-12-09, started 15:23 UTC.
- **C**: 2026-12-09, started 15:35 UTC.

Per-ticket details: [A](eval/results_v3_step_a_short_prompt.json), [B](eval/results_v3_step_b_cache.json),
[C](eval/results_v3_step_c_cache_routing.json).

| Metric | A: short prompt | B: + cache | C: + cache + routing |
|---|---|---|---|
| Category accuracy | 92.5 % (37 / 40) | 97.5 % (39 / 40) | 90.0 % (36 / 40) |
| Priority accuracy | 97.5 % (39 / 40) | 92.5 % (37 / 40) | 95.0 % (38 / 40) |
| Tool-call accuracy (exact set) | 77.5 % (31 / 40) | 82.5 % (33 / 40) | 77.5 % (31 / 40) |
| Handoff accuracy (`needs_human`) | 92.5 % (37 / 40) | 95.0 % (38 / 40) | 90.0 % (36 / 40) |
| Tickets fully correct (all 4) | 70.0 % (28 / 40) | 72.5 % (29 / 40) | 65.0 % (26 / 40) |
| Failed tickets (not fully correct) | 12 | 11 | 14 |
| Crashed tickets (exception) | 0 | 0 | 0 |
| Tickets retried by the evaluation script after a 429 ² | 0 | 0 | 0 |
| Average latency per ticket | 2.08 s | 2.48 s | 5.71 s |
| Median latency per ticket | 1.52 s | 1.80 s | 2.35 s |
| Average tokens per ticket | 1,983 | 2,056 | 2,201 |
| Average **estimated** cost per ticket | $0.000724 | $0.000748 | $0.000642 |

**Note on noise.** The cache does not change what the model sees, so it cannot change its decisions. The
accuracy differences between A and B (1 to 2 tickets per metric) are therefore run-to-run noise. The totals hide
how large that noise is per ticket. Between A and B, 7 tickets change their "fully correct" result (3 get worse,
4 get better), and 8 tickets change their tool-call result. Running the same v2 code twice (2026-12-05 and
2026-12-08) gives the same picture: 34 vs 35 fully correct, with 3 tickets changing (T02, T04, T25).
A vs A2 cannot be used to measure noise, because the prompt differs. Even its 6-ticket gap (28 vs 34) is not
significant: exact McNemar p = 0.18. **On 40 tickets, differences of a few tickets are not significant**, and
several runs or a larger set would be needed to confirm any of them.

² Script-level retries only. The Groq SDK's own automatic retries are not counted here: there were 0 in A,
1 in B (0.4 s, T01) and 3 in C (3.1 s, T22). They are included in the latencies.

For reference, the v2 prompt re-run on 2026-12-08 under the same conditions
([eval/results_v2_rerun.json](eval/results_v2_rerun.json)) reached 87.5 % fully correct (35 / 40), with
2,387 tokens and $0.000857 per ticket on average.

### What each optimization really changed

**Short prompt (step A): fewer tokens, lower quality, so it is NOT in v3.** Measured by Groq, the prompt went from
557 tokens (v2) to 372 tokens (`short_a`), and the first request (prompt + tool schemas + ticket) went from 948 to
763 tokens. Fully correct tickets went from 87.5 % (v2 re-run) to 70 %. The "repetitions" that were removed were
what made the model follow the rules: it skipped interventions that the data confirmed (T14, T15, T19, T22) and
looked up machines when the ticket gave no ID (T08, T16).

A second version, `short`, keeps the golden rule and the five tool rules word for word. It has 476 tokens and was
measured at 85 % fully correct (34 / 40, [eval/results_v3_step_a2_short_prompt.json](eval/results_v3_step_a2_short_prompt.json)),
with 2,303 tokens per ticket against 2,387 for v2. That is one ticket below v2 for a 3.5 % token saving, so it
is also left out. This second version was written after looking at the step A errors on the same 40 tickets.

**Cache (A → B): no measurable effect on tokens, cost or quality, which is expected.** All of its hits (10 in B,
11 in C) come from one place: `create_intervention` checks that the machine exists, and that check reuses the
`get_machine_status` lookup done just before. The model never repeated the same lookup in these runs. The saving
is one local database query per intervention ticket. Average tool time per ticket went from 27 ms (A) to 25 ms
(B), next to about 2 s of LLM time. Because the cache returns exactly the same data, it cannot change the model's
answers: the differences between A and B (+1 fully correct ticket, +73 tokens, +0.40 s average) are run-to-run
variation. The extra B latency comes from one ticket, T01 (16.5 s, a slow first connection, with only 0.4 s
spent in SDK retries). The cache is **kept in v3** because it is safe and saves database work. It does not
make the agent faster or cheaper in a way these runs can measure.

**Routing (B → C): cheaper, but worse and unsafe, so it is NOT in v3** (`ROUTING` stays off by default).
- **Cost:** the average dropped from $0.000748 to $0.000642 per ticket (−14 %). On the 15 simple tickets it went
  from $0.000482 to $0.000142. This comes only from the lower price of gpt-oss-20b (see "About the cost").
- **Tokens:** tokens per simple ticket went **up**, from 1,304 to 1,527. The small model made extra calls:
  three times it called a tool named `functions.submit_triage`, which does not exist (T32, T37, T39), and once
  it looked up made-up machine IDs (T16).
- **Quality:** fully correct simple tickets fell from 73.3 % (11 / 15) in B to 53.3 % (8 / 15) in C.
- **Safety:** on T25 ("Rupture de sandwichs à Nantes", no machine ID), the small model **created a real
  intervention on FR-201, a fridge in Paris**, with `needs_human: false` and confidence 0.9. The handoff rule in
  code did not stop it, because that rule only checks confidence and category.
- **Latency:** C was slower (5.71 s on average), but this is **not caused by routing**. Five consecutive tickets
  (T21–T25) were very slow on **both** models (T22: 73.9 s, of which only 3.1 s were SDK retry waits). On the
  complex tickets, which use the same model in B and C, the average went from 3.24 s to 6.92 s while the median
  stayed about the same (2.77 s, then 2.62 s). This points to a slowdown on the Groq or network side during the
  run. The cause was not measured.

**Is any of this significant on 40 tickets? No.** An exact McNemar test on the per-ticket "fully correct" results
gives p = 1.00 for A vs B (3 tickets better in A, 4 in B), p = 0.55 for B vs C (7 vs 4) and p = 0.75 for A vs C.
With 40 tickets, a difference of a few tickets cannot be told apart from run-to-run variation. Proving a change of
about 5 points would need several runs or many more tickets. The decisions above rely on what each change is,
not on the scores alone. The cache cannot change the answers. The short prompts and the routing lowered the scores
every time they were measured. On top of that, routing caused one concrete unsafe action (T25).

### What v3 contains

- **Kept:** the tool cache (on by default, `TICKETPILOT_TOOL_CACHE`); per-model cost estimates; the per-ticket
  `model`, `ticket_type`, `cache_hits`, `llm_time_ms` and `tool_time_ms` in the results and in the API log line;
  and an evaluation script that retries a ticket after a rate limit (429) or a connection error instead of
  counting it as a model error, and stops cleanly if the daily quota runs out.
- **Available but off by default:** the short prompts (`TICKETPILOT_PROMPT=short` or `short_a`) and routing
  (`TICKETPILOT_ROUTING=1`). The default prompt stays the v2 prompt.
- **Measured:** the v3 default (v2 prompt + cache + guardrail) had its own 40-ticket run on 2026-12-14
  (see "Headline result").
- **Guardrail added after these runs:** the code now refuses `create_intervention` for a machine ID that the
  ticket does not contain, whatever the configuration (see "How the agent works"). This blocks the T25 case
  ([tests/test_guardrail.py](tests/test_guardrail.py) replays it offline). The A/B/C runs above were measured
  **before** this guardrail existed. The default-configuration run includes it, but it never fired there.

### Groq free-tier limits met during these runs

The free tier allows 8,000 tokens per minute and **200,000 tokens per day for each model**. The daily limit does
not appear in the rate-limit headers. One 40-ticket run uses about 80,000–95,000 tokens on gpt-oss-120b, so only
two full runs fit in 24 hours. A first attempt at run B on 2026-12-08 hit the daily limit after 9 tickets. It was
thrown away entirely, and run B was redone the next day.

On 2026-12-14 the headers showed a limit of **100 requests** (`x-ratelimit-limit-requests`) instead of 1,000.
A full run makes about 100 requests, so `--resume` was added in case the run stopped on that limit. The
default-configuration run made 98 LLM requests plus 14 automatic SDK retries without being stopped, so how this
limit is counted is not clear. It was not investigated further.

## Tests

```bash
pytest -q
```

77 tests run offline: the LLM is replaced by a fake client and the database by in-memory functions. They cover
the tool loop, the handoff rule (low confidence, out of scope, LLM-requested handoff), validation errors, the
step limit, the final-answer reminder, Groq error recovery, answer parsing, the Flask API (including the JSON
log line) and the metrics. They also cover the v3 options ([tests/test_v3.py](tests/test_v3.py)): the prompt
selection, the cache (hits, no reuse across tickets, separate keys), the routing rule and the per-model cost,
and the machine-ID guardrail for every combination of prompt, cache and routing
([tests/test_guardrail.py](tests/test_guardrail.py)). [tests/test_evaluate_resume.py](tests/test_evaluate_resume.py)
checks `--resume`: an interrupted run, resumed, gives the same results and file format as an uninterrupted one,
and resuming is refused when the prompt, cache, routing or model differ.

## Limits

- **The same 40 tickets were used for both development and evaluation.** They were used for smoke tests while
  building the agent, then to decide the v2 corrections, and then to measure v2. The corrections are general
  rules, but they were still chosen by looking at errors on this same set. **The v2 scores are therefore
  optimistic**, and a new, unseen ticket set is needed to know the real accuracy. The same applies to v3:
  the `short` prompt and the decisions to keep or drop each optimization were based on these same 40 tickets.
- **Small, synthetic, self-labeled dataset.** 40 tickets written by the same author as the prompt is not a
  benchmark. A real evaluation needs real (anonymized) tickets labeled by support agents, and several runs to
  measure the variation between runs.
- **Confidence is self-reported by the LLM** and is not calibrated. Every wrong answer in v1 and v2 had a
  confidence between 0.93 and 0.99, so the 0.6 threshold never caught them. The rule-based checks matter more
  than the score.
- **The LLM does not always follow the policy**, as shown by the skipped tool calls on T22, T28 and T29.
  Critical rules should be enforced in code, as is already done for interventions. For example, the code could
  refuse a final answer for a ticket with a machine ID when `get_machine_status` was never called.
- **Free-tier rate limits** (8,000 tokens per minute) make throughput low: about 3–4 tickets per minute.
- **Cost estimate only**, based on unverified prices (see above).
- **Simple infrastructure:** one database connection per query, no authentication on the API, no queue, no
  retries on the database side. These are fine for a demo but not for production.
- **The v1 and v2 evaluations ran before the Docker setup existed.** They used a real PostgreSQL 16.2 for
  Windows, started with the `pgserver` Python package (a local test tool, not in `requirements.txt`) and loaded
  from the same SQL files with `scripts/seed.py`. PostgreSQL now runs in Docker, and Docker + n8n were tested
  end to end (see "Tested with Docker"), but the evaluation was not re-run on the Docker database.
  The pytest suite does not use PostgreSQL at all.
- **The machine-ID guardrail only checks that the machine is named in the ticket.** It stops the model from
  targeting a machine that the ticket does not name, but a customer can still write any valid machine ID in their
  ticket, and an intervention can then be created on it if the tool data confirms a problem.
- Data dates are relative to seeding time: re-run `scripts/seed.py` to refresh "expired" and telemetry ages.

## Project layout

```
ticketpilot/      agent.py, tools.py, db.py, api.py, config.py, logging_utils.py, evaluation.py, router.py
db/               schema + synthetic seed (also mounted into the Postgres container)
scripts/          seed.py, evaluate.py, count_prompt_tokens.py
eval/             tickets.jsonl (labels), results_*.json (per-ticket results of every run: v1, v2, v2 re-run, v3 steps, v3 default)
n8n/              exported workflow
docs/             screenshots of the n8n workflow runs
tests/            offline pytest suite
```
