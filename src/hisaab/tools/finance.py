"""Finance tools: plain Python functions over the v_txn_safe view.

Kept framework-free on purpose. agent/tools.py wraps them as LangChain tools,
which keeps them unit-testable without an LLM in the loop.

Design choices worth defending in an interview:
  * Structured parameters, not text-to-SQL. The model picks filters and a group_by
    from an allowlist, and we build parameterized SQL. No injection, no surprise
    full-table scans, and the tool contract is what you evaluate.
  * Reads v_txn_safe only: the tool physically can't return narration_raw.
  * Returns rupees as floats (2dp), never paise ints: fewer unit mistakes by the model.
  * `counterparty` arguments are TOKENS (PERSON_xxxx). The masked user question
    already contains the token, so the model passes it through unchanged.
"""

from __future__ import annotations

import sqlite3
from typing import Literal

from hisaab.db.store import TAXONOMY, subcategory_id

GroupBy = Literal["category", "subcategory", "month", "counterparty"]
_GROUP_COL = {
    "category": "category",
    "subcategory": "subcategory",
    "month": "month",
    "counterparty": "counterparty",
}


def _clean(v: str | None) -> str | None:
    """Models may send 'PERSON_3fa91c\\n': Claude 4.5+ keeps trailing newlines in tool
    string params. An exact SQL match would then silently return nothing, so normalise."""
    if v is None:
        return None
    v = v.strip()
    return v or None


def _where(
    start_month: str | None,
    end_month: str | None,
    category: str | None,
    subcategory: str | None,
    counterparty: str | None,
    direction: str,
) -> tuple[str, list]:
    start_month, end_month, category, subcategory, counterparty = map(
        _clean, (start_month, end_month, category, subcategory, counterparty)
    )
    direction = (_clean(direction) or "DR").upper()
    clauses, args = ["direction = ?"], [direction]
    if start_month:
        clauses.append("month >= ?")
        args.append(start_month)
    if end_month:
        clauses.append("month <= ?")
        args.append(end_month)
    if category:
        clauses.append("category = ?")
        args.append(category)
    if subcategory:
        clauses.append("subcategory = ?")
        args.append(subcategory)
    if counterparty:
        clauses.append("counterparty = ?")
        args.append(counterparty)
    return " AND ".join(clauses), args


def spend_summary(
    conn: sqlite3.Connection,
    group_by: GroupBy = "category",
    start_month: str | None = None,
    end_month: str | None = None,
    category: str | None = None,
    subcategory: str | None = None,
    counterparty: str | None = None,
    direction: Literal["DR", "CR"] = "DR",
) -> dict:
    """Totals grouped by one dimension. Months are 'YYYY-MM' (inclusive)."""
    if group_by not in _GROUP_COL:
        raise ValueError(f"group_by must be one of {list(_GROUP_COL)}")
    where, args = _where(start_month, end_month, category, subcategory, counterparty, direction)
    col = _GROUP_COL[group_by]
    rows = conn.execute(
        f"""SELECT {col} AS key, ROUND(SUM(amount_inr), 2) AS total_inr, COUNT(*) AS count
            FROM v_txn_safe WHERE {where} GROUP BY {col} ORDER BY total_inr DESC""",
        args,
    ).fetchall()
    return {
        "group_by": group_by,
        "direction": direction,
        "filters": {
            "start_month": start_month,
            "end_month": end_month,
            "category": category,
            "subcategory": subcategory,
            "counterparty": counterparty,
        },
        "rows": [dict(r) for r in rows],
        "grand_total_inr": round(sum(r["total_inr"] for r in rows), 2),
    }


def find_transactions(
    conn: sqlite3.Connection,
    start_month: str | None = None,
    end_month: str | None = None,
    category: str | None = None,
    subcategory: str | None = None,
    counterparty: str | None = None,
    direction: Literal["DR", "CR"] = "DR",
    min_amount_inr: float | None = None,
    limit: int = 25,
) -> dict:
    where, args = _where(start_month, end_month, category, subcategory, counterparty, direction)
    if min_amount_inr is not None:
        where += " AND amount_inr >= ?"
        args.append(min_amount_inr)
    limit = max(1, min(int(limit), 100))
    rows = conn.execute(
        f"""SELECT txn_date, amount_inr, channel, counterparty, category, subcategory
            FROM v_txn_safe WHERE {where} ORDER BY txn_date DESC LIMIT {limit}""",
        args,
    ).fetchall()
    return {"rows": [dict(r) for r in rows], "returned": len(rows), "limit": limit}


def list_categories() -> dict:
    return {"taxonomy": TAXONOMY}


def create_budget_rule(
    conn: sqlite3.Connection,
    category: str,
    subcategory: str,
    monthly_cap_inr: float,
    approved_by: str,
    trace_id: str | None = None,
) -> dict:
    """WRITE. Only ever called after a human approves (LangGraph interrupt)."""
    cid = subcategory_id(conn, category, subcategory)
    with conn:
        cur = conn.execute(
            "INSERT INTO budget_rules (category_id, monthly_cap_paise, approved_by, trace_id) VALUES (?,?,?,?)",
            (cid, int(round(monthly_cap_inr * 100)), approved_by, trace_id),
        )
    return {
        "budget_rule_id": cur.lastrowid,
        "category": category,
        "subcategory": subcategory,
        "monthly_cap_inr": monthly_cap_inr,
    }
