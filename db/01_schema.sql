-- ticketpilot schema. All data in this database is synthetic.
DROP TABLE IF EXISTS interventions;
DROP TABLE IF EXISTS stock;
DROP TABLE IF EXISTS machines;

CREATE TABLE machines (
    id             TEXT PRIMARY KEY,          -- e.g. VM-101 (vending) or FR-201 (fridge)
    site           TEXT NOT NULL,             -- e.g. Paris-La-Defense
    type           TEXT NOT NULL CHECK (type IN ('vending', 'fridge')),
    status         TEXT NOT NULL CHECK (status IN ('ok', 'error', 'offline', 'maintenance')),
    temperature_c  NUMERIC(4, 1),             -- last reported temperature (fridges only)
    error_code     TEXT,                      -- last error code, NULL if none
    last_telemetry TIMESTAMPTZ NOT NULL       -- last time the machine sent data
);

CREATE TABLE stock (
    id          SERIAL PRIMARY KEY,
    site        TEXT NOT NULL,
    product     TEXT NOT NULL,
    quantity    INTEGER NOT NULL CHECK (quantity >= 0),
    expiry_date DATE NOT NULL
);

CREATE TABLE interventions (
    id         SERIAL PRIMARY KEY,
    machine_id TEXT NOT NULL REFERENCES machines (id),
    priority   TEXT NOT NULL CHECK (priority IN ('low', 'medium', 'high')),
    reason     TEXT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'open',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
