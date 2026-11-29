"""SQLite access: connection, schema init, taxonomy + seed rules.

Two database files, on purpose:
  data/hisaab.db  - transactions, categories, rules, budgets (the "system of record")
  data/vault.db   - token <-> raw PII mapping (see privacy/vault.py)
Splitting them keeps the token mapping apart from the ledger. It does NOT make
hisaab.db safe to share: transactions keeps raw narrations and names in *_raw
columns. Treat both files as private. Next step for real use: SQLCipher
(encrypted SQLite) for both.
"""

from __future__ import annotations

import sqlite3
from importlib import resources
from pathlib import Path

# Two-level taxonomy: category -> subcategories.
# The synthetic generator labels every txn with one of these subcategories,
# so categorizer accuracy can be measured against data/ground_truth/labels.csv.
TAXONOMY: dict[str, list[str]] = {
    "Income": ["Salary", "Interest", "Refund"],
    "Housing": ["Rent", "Home Loan EMI", "Maintenance"],
    "Utilities": ["Electricity", "Internet", "Mobile", "Cooking Gas"],
    "Food": ["Groceries", "Dining & Delivery"],
    "Transport": ["Fuel", "Cab & Auto"],
    "Health": ["Doctor & Diagnostics", "Pharmacy", "Insurance Premium"],
    "Family": ["Childcare", "Household Help"],
    "Shopping": ["Online", "Clothing"],
    "Entertainment": ["Subscriptions", "Movies & Outings"],
    "Investments": ["Mutual Fund SIP"],
    "Transfers": ["Family Transfer", "To Friends", "From Friends"],
    "Cash": ["ATM Withdrawal"],
    "Fees": ["Bank Charges"],
    "Uncategorized": ["Needs Review"],
}

# Deterministic rules for the obvious stuff. Deliberately NOT exhaustive:
# merchants like Swiggy/Zepto/Uber are left for the local LLM so that step
# has real work to do (and you can measure it).
SEED_RULES: list[tuple[str, str, str]] = [
    # (regex on narration, category, subcategory)
    (r"/SALARY ", "Income", "Salary"),
    (r"^INT\.PD", "Income", "Interest"),
    (r"/REFUND/", "Income", "Refund"),
    (r"HOME FINANCE/.*EMI", "Housing", "Home Loan EMI"),
    (r"BESCOM", "Utilities", "Electricity"),
    (r"FIBERNET", "Utilities", "Internet"),
    (r"/AIRTEL/", "Utilities", "Mobile"),
    (r"^ATM/CASH", "Cash", "ATM Withdrawal"),
    (r"SMS ALERT CHGS", "Fees", "Bank Charges"),
    (r"BSE STAR MF/SIP", "Investments", "Mutual Fund SIP"),
    (r"NETFLIX", "Entertainment", "Subscriptions"),
]


def connect(path: str | Path) -> sqlite3.Connection:
    # LangGraph's ToolNode runs tools on worker threads; agent/tools.py serializes access
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    sql = resources.files("hisaab.db").joinpath("schema.sql").read_text(encoding="utf-8")
    conn.executescript(sql)
    _seed_taxonomy(conn)
    _seed_rules(conn)
    conn.commit()


def _seed_taxonomy(conn: sqlite3.Connection) -> None:
    for parent, subs in TAXONOMY.items():
        conn.execute("INSERT OR IGNORE INTO categories (name, parent_id) VALUES (?, NULL)", (parent,))
        pid = conn.execute(
            "SELECT id FROM categories WHERE name = ? AND parent_id IS NULL", (parent,)
        ).fetchone()["id"]
        for s in subs:
            conn.execute("INSERT OR IGNORE INTO categories (name, parent_id) VALUES (?, ?)", (s, pid))


def subcategory_id(conn: sqlite3.Connection, category: str, subcategory: str) -> int:
    row = conn.execute(
        """SELECT s.id FROM categories s JOIN categories p ON p.id = s.parent_id
           WHERE p.name = ? AND s.name = ?""",
        (category, subcategory),
    ).fetchone()
    if row is None:
        raise KeyError(f"Unknown category {category}/{subcategory}")
    return row["id"]


def _seed_rules(conn: sqlite3.Connection) -> None:
    if conn.execute("SELECT COUNT(*) FROM category_rules WHERE source = 'seed'").fetchone()[0]:
        return
    for pattern, cat, sub in SEED_RULES:
        conn.execute(
            "INSERT INTO category_rules (match_field, pattern, category_id, priority, source) "
            "VALUES ('narration', ?, ?, 100, 'seed')",
            (pattern, subcategory_id(conn, cat, sub)),
        )


def taxonomy_for_prompt() -> str:
    """Compact taxonomy string for the categorizer prompt."""
    return "\n".join(f"- {c}: {', '.join(s)}" for c, s in TAXONOMY.items())
