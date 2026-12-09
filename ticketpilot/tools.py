"""The tools the agent can call: their JSON schemas (sent to the LLM) and their Python code."""

from ticketpilot import db

SITES = ["Paris-La-Defense", "Lyon-Part-Dieu", "Lille-Europe", "Nantes-Gare", "Bordeaux-Campus"]
PRODUCTS = ["sandwich", "salad", "water", "cola", "yogurt", "chips", "coffee"]
PRIORITIES = ["low", "medium", "high"]
CATEGORIES = ["machine_fault", "temperature_issue", "stock_issue", "payment_issue", "out_of_scope"]

# Name of the special tool the agent calls to give its final answer (see agent.py).
SUBMIT_TOOL = "submit_triage"

# JSON Schema descriptions in the OpenAI "function calling" format, which Groq uses.
# The LLM only sees these descriptions: it never sees the Python code below.
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_machine_status",
            "description": "Get the live status of a machine: site, type, status "
            "(ok, error, offline, maintenance), temperature (fridges), error code, last telemetry.",
            "parameters": {
                "type": "object",
                "properties": {
                    "machine_id": {"type": "string", "description": "Machine ID, e.g. VM-101 or FR-201"},
                },
                "required": ["machine_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock",
            "description": "Get quantity and expiry date of a product at a site.",
            "parameters": {
                "type": "object",
                "properties": {
                    "site": {"type": "string", "description": "One of: " + ", ".join(SITES)},
                    "product": {"type": "string", "description": "English name, one of: " + ", ".join(PRODUCTS)},
                },
                "required": ["site", "product"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_intervention",
            "description": "Send a technician to a machine. Only use it when the tool data confirms a problem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "machine_id": {"type": "string"},
                    "priority": {"type": "string", "enum": PRIORITIES},
                    "reason": {"type": "string", "description": "Short reason for the technician"},
                },
                "required": ["machine_id", "priority", "reason"],
            },
        },
    },
    {
        # Not a real action: calling it IS the final answer. Using a tool for the
        # answer means the JSON follows a schema (enums, types) instead of free text.
        "type": "function",
        "function": {
            "name": SUBMIT_TOOL,
            "description": "Submit the final triage. Call it exactly once, after the other tools.",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": CATEGORIES},
                    "priority": {"type": "string", "enum": PRIORITIES},
                    "summary": {"type": "string", "description": "One sentence in English"},
                    "needs_human": {"type": "boolean"},
                    "confidence": {"type": "number", "description": "From 0 to 1"},
                },
                "required": ["category", "priority", "summary", "needs_human", "confidence"],
            },
        },
    },
]


def get_machine_status(machine_id: str, get_machine=None) -> dict:
    """Tool: status of one machine, or an error the LLM can read.

    `get_machine` replaces db.get_machine (the agent passes a cached version, see agent.py).
    """
    machine = (get_machine or db.get_machine)(machine_id)
    if machine is None:
        return {"error": f"Unknown machine_id '{machine_id}'."}
    return machine


def get_stock(site: str, product: str, get_stock_rows=None, list_sites=None) -> dict:
    """Tool: stock of a product at a site. If nothing matches, list the valid sites."""
    rows = (get_stock_rows or db.get_stock)(site, product)
    if not rows:
        # Give the LLM what it needs to correct itself on its next call.
        return {"items": [], "message": "No match.", "known_sites": (list_sites or db.list_sites)(),
                "known_products": PRODUCTS}
    return {"items": rows}


def check_intervention(machine_id: str, priority: str, reason: str, get_machine=None) -> dict:
    """Validate the arguments of create_intervention WITHOUT writing to the database.

    The agent writes the intervention only at the end, after the human handoff rule
    (see agent.py). Returns {"error": ...} or {"ok": True}.
    """
    if priority not in PRIORITIES:
        return {"error": f"priority must be one of {PRIORITIES}."}
    if not reason or not reason.strip():
        return {"error": "reason must not be empty."}
    if (get_machine or db.get_machine)(machine_id) is None:
        return {"error": f"Unknown machine_id '{machine_id}'."}
    return {"ok": True}
