-- Hisaab system of record (SQLite). See docs/adr/0002-sql-for-numbers-rag-for-prose.md
--
-- Design rules:
--   * Money is INTEGER paise. Never floats for money (0.1 + 0.2 != 0.3).
--   * Raw PII lives ONLY in columns suffixed _raw (and in vault.db). The agent's
--     tools read the v_txn_safe view, which exposes tokens instead of raw values.
--     Least privilege enforced by the data model, not by prompt instructions.
--   * Statements are ingested idempotently, keyed by file sha256.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS categories (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    parent_id   INTEGER REFERENCES categories(id),
    UNIQUE (name, parent_id)
);

CREATE TABLE IF NOT EXISTS accounts (
    id              INTEGER PRIMARY KEY,
    bank_name       TEXT NOT NULL,
    account_token   TEXT NOT NULL UNIQUE,     -- e.g. ACCT_3f9a1c (raw number is in vault)
    account_type    TEXT NOT NULL DEFAULT 'SAVINGS'
);

CREATE TABLE IF NOT EXISTS statements (
    id              INTEGER PRIMARY KEY,
    account_id      INTEGER NOT NULL REFERENCES accounts(id),
    source_file     TEXT NOT NULL,
    sha256          TEXT NOT NULL UNIQUE,     -- idempotency key: re-ingesting is a no-op
    period_start    TEXT NOT NULL,            -- ISO date
    period_end      TEXT NOT NULL,
    opening_paise   INTEGER NOT NULL,
    closing_paise   INTEGER NOT NULL,
    ingested_at     TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS transactions (
    id                  INTEGER PRIMARY KEY,
    statement_id        INTEGER NOT NULL REFERENCES statements(id),
    txn_date            TEXT NOT NULL,        -- ISO date
    direction           TEXT NOT NULL CHECK (direction IN ('DR', 'CR')),
    amount_paise        INTEGER NOT NULL CHECK (amount_paise > 0),
    balance_paise       INTEGER NOT NULL,
    channel             TEXT NOT NULL,        -- UPI | NEFT | ACH | POS | ATM | SI | INT | CHG | OTHER
    narration_raw       TEXT NOT NULL,        -- PII. Never leaves the machine.
    ref_no              TEXT,
    counterparty_raw    TEXT,                 -- PII when it is a person
    counterparty_token  TEXT,                 -- PERSON_xxxxxx / MERCHANT name (merchants are not PII)
    counterparty_kind   TEXT CHECK (counterparty_kind IN ('person', 'merchant', 'bank', 'unknown')),
    category_id         INTEGER REFERENCES categories(id),   -- points at a SUBcategory row
    category_source     TEXT CHECK (category_source IN ('rule', 'llm', 'user')),
    category_confidence REAL,
    created_at          TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (statement_id, txn_date, ref_no, amount_paise, direction)
);
CREATE INDEX IF NOT EXISTS ix_txn_date ON transactions (txn_date);
CREATE INDEX IF NOT EXISTS ix_txn_cat ON transactions (category_id);
CREATE INDEX IF NOT EXISTS ix_txn_cp ON transactions (counterparty_token);

-- Rules: first match wins by priority. User corrections become rules ("learning loop").
CREATE TABLE IF NOT EXISTS category_rules (
    id              INTEGER PRIMARY KEY,
    match_field     TEXT NOT NULL CHECK (match_field IN ('narration', 'counterparty_token')),
    pattern         TEXT NOT NULL,            -- regex (narration) or exact token
    category_id     INTEGER NOT NULL REFERENCES categories(id),
    priority        INTEGER NOT NULL DEFAULT 100,
    source          TEXT NOT NULL DEFAULT 'seed' CHECK (source IN ('seed', 'user')),
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

-- Written by the agent ONLY after human approval (LangGraph interrupt).
CREATE TABLE IF NOT EXISTS budget_rules (
    id                  INTEGER PRIMARY KEY,
    category_id         INTEGER NOT NULL REFERENCES categories(id),
    monthly_cap_paise   INTEGER NOT NULL CHECK (monthly_cap_paise > 0),
    approved_by         TEXT NOT NULL,
    trace_id            TEXT,                 -- MLflow trace that proposed it (audit)
    created_at          TEXT NOT NULL DEFAULT (datetime('now'))
);

-- The ONLY relation agent tools may read. No *_raw columns.
CREATE VIEW IF NOT EXISTS v_txn_safe AS
SELECT
    t.id,
    t.txn_date,
    substr(t.txn_date, 1, 7)          AS month,
    t.direction,
    t.amount_paise / 100.0            AS amount_inr,
    t.channel,
    t.counterparty_token              AS counterparty,
    t.counterparty_kind,
    sub.name                          AS subcategory,
    parent.name                       AS category,
    t.category_source
FROM transactions t
LEFT JOIN categories sub    ON sub.id = t.category_id
LEFT JOIN categories parent ON parent.id = sub.parent_id;
