"""PostgreSQL access. Every function opens a short connection, runs one query and closes it.

Simple rather than fast: fine for a demo, a real service would use a connection pool.
"""

import psycopg2
from psycopg2.extras import RealDictCursor

from ticketpilot import config


def _query(sql: str, params: tuple = ()) -> list:
    """Run one SQL statement and return the rows as a list of dicts."""
    conn = psycopg2.connect(config.DATABASE_URL)
    try:
        # "with conn" commits on success and rolls back on error.
        with conn:
            # RealDictCursor returns {"column": value} instead of tuples.
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                # Parameters are passed separately (%s): psycopg2 escapes them,
                # so the LLM cannot inject SQL through tool arguments.
                cur.execute(sql, params)
                return [dict(row) for row in cur.fetchall()]
    finally:
        conn.close()


def get_machine(machine_id: str):
    """Return one machine as a dict, or None if the ID does not exist."""
    rows = _query(
        """
        SELECT id, site, type, status, temperature_c, error_code, last_telemetry,
               ROUND(EXTRACT(EPOCH FROM NOW() - last_telemetry) / 60) AS minutes_since_telemetry
        FROM machines
        WHERE id = %s
        """,
        (machine_id.strip().upper(),),
    )
    return rows[0] if rows else None


def get_stock(site: str, product: str) -> list:
    """Return stock rows matching the site and product (case-insensitive, partial match)."""
    return _query(
        """
        SELECT site, product, quantity, expiry_date,
               expiry_date < CURRENT_DATE AS expired
        FROM stock
        WHERE site ILIKE %s AND product ILIKE %s
        ORDER BY site, product
        """,
        (f"%{site.strip()}%", f"%{product.strip()}%"),
    )


def list_sites() -> list:
    """All known site names, used to help the agent when it guesses a wrong site."""
    return [row["site"] for row in _query("SELECT DISTINCT site FROM machines ORDER BY site")]


def insert_intervention(machine_id: str, priority: str, reason: str) -> int:
    """Create an intervention and return its ID."""
    rows = _query(
        "INSERT INTO interventions (machine_id, priority, reason) VALUES (%s, %s, %s) RETURNING id",
        (machine_id.strip().upper(), priority, reason),
    )
    return rows[0]["id"]
