-- Synthetic seed data. Dates are relative to NOW()/CURRENT_DATE so that
-- "expired" and "stale telemetry" stay meaningful: re-run scripts/seed.py to refresh them.

INSERT INTO machines (id, site, type, status, temperature_c, error_code, last_telemetry) VALUES
    ('VM-101', 'Paris-La-Defense', 'vending', 'ok',          NULL, NULL,        NOW() - INTERVAL '2 minutes'),
    ('VM-102', 'Paris-La-Defense', 'vending', 'error',       NULL, 'E42_MOTOR', NOW() - INTERVAL '4 minutes'),
    ('VM-103', 'Lyon-Part-Dieu',   'vending', 'offline',     NULL, NULL,        NOW() - INTERVAL '6 hours'),
    ('VM-104', 'Lille-Europe',     'vending', 'ok',          NULL, NULL,        NOW() - INTERVAL '1 minute'),
    ('VM-105', 'Nantes-Gare',      'vending', 'maintenance', NULL, NULL,        NOW() - INTERVAL '30 minutes'),
    ('VM-106', 'Bordeaux-Campus',  'vending', 'ok',          NULL, NULL,        NOW() - INTERVAL '3 minutes'),
    ('FR-201', 'Paris-La-Defense', 'fridge',  'ok',          4.1,  NULL,        NOW() - INTERVAL '2 minutes'),
    ('FR-202', 'Lyon-Part-Dieu',   'fridge',  'ok',          11.5, NULL,        NOW() - INTERVAL '5 minutes'),
    ('FR-203', 'Lille-Europe',     'fridge',  'offline',     NULL, NULL,        NOW() - INTERVAL '1 day'),
    ('FR-204', 'Nantes-Gare',      'fridge',  'ok',          3.8,  NULL,        NOW() - INTERVAL '1 minute'),
    ('FR-205', 'Bordeaux-Campus',  'fridge',  'error',       9.2,  'DOOR_OPEN', NOW() - INTERVAL '2 minutes');

INSERT INTO stock (site, product, quantity, expiry_date) VALUES
    ('Paris-La-Defense', 'sandwich', 12, CURRENT_DATE + 2),
    ('Paris-La-Defense', 'salad',     0, CURRENT_DATE + 3),
    ('Paris-La-Defense', 'water',    40, CURRENT_DATE + 300),
    ('Paris-La-Defense', 'cola',     25, CURRENT_DATE + 200),
    ('Paris-La-Defense', 'yogurt',    8, CURRENT_DATE - 1),
    ('Lyon-Part-Dieu',   'sandwich',  5, CURRENT_DATE - 2),
    ('Lyon-Part-Dieu',   'salad',     7, CURRENT_DATE + 2),
    ('Lyon-Part-Dieu',   'water',     0, CURRENT_DATE + 300),
    ('Lyon-Part-Dieu',   'cola',     30, CURRENT_DATE + 200),
    ('Lille-Europe',     'sandwich', 10, CURRENT_DATE + 1),
    ('Lille-Europe',     'water',    20, CURRENT_DATE + 300),
    ('Lille-Europe',     'chips',     0, CURRENT_DATE + 90),
    ('Nantes-Gare',      'yogurt',   15, CURRENT_DATE + 5),
    ('Nantes-Gare',      'sandwich',  0, CURRENT_DATE + 2),
    ('Nantes-Gare',      'cola',     12, CURRENT_DATE + 200),
    ('Bordeaux-Campus',  'salad',     6, CURRENT_DATE + 1),
    ('Bordeaux-Campus',  'water',    18, CURRENT_DATE + 300),
    ('Bordeaux-Campus',  'coffee',    0, CURRENT_DATE + 120);

INSERT INTO interventions (machine_id, priority, reason, status, created_at) VALUES
    ('VM-105', 'medium', 'Scheduled maintenance: coin mechanism replacement', 'open', NOW() - INTERVAL '1 hour'),
    ('FR-204', 'low',    'Routine cleaning',                                  'done', NOW() - INTERVAL '3 days');
