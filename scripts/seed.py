"""(Re)create the tables and load the synthetic data.

Usage: python scripts/seed.py
Docker runs the same SQL files automatically the first time; use this script to reset the data.
"""

import os
import sys
from pathlib import Path

# Make the "ticketpilot" package importable when running this file directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import psycopg2  # noqa: E402

from ticketpilot import config  # noqa: E402

DB_DIR = Path(__file__).resolve().parent.parent / "db"


def main():
    conn = psycopg2.connect(config.DATABASE_URL)
    try:
        with conn, conn.cursor() as cur:  # one transaction: all files or nothing
            for sql_file in sorted(DB_DIR.glob("*.sql")):  # 01_schema.sql, then 02_seed.sql
                cur.execute(sql_file.read_text(encoding="utf-8"))
                print(f"ran {sql_file.name}")
    finally:
        conn.close()
    print("database seeded (synthetic data)")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent.parent)
    main()
