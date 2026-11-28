"""Ingestion workflow: PDF -> parse -> tokenize -> categorize -> SQLite. Runs fully local.

    statement.pdf
      │ sha256 already ingested? -> skip (idempotent)
      ▼
    parse_statement()         deterministic, balance-reconciled
      ▼
    tokenize identities       account no, holder, person counterparties + VPAs -> vault
      ▼
    categorize()              rules -> local LLM -> Needs Review
      ▼
    generalize sensitive      Health merchants become ORG_ tokens (quasi-identifiers)
      ▼
    INSERT (one transaction)  all-or-nothing per statement

Answer to "do we query the raw PDFs every time?": no. Statements are parsed ONCE
into SQL. Numbers come from SQL (exact, cheap, testable). RAG is only for prose
documents (loan letter, policy, rent agreement) where the question is
"what does it say?" and not "how much?". See docs/adr/0002.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path

from hisaab.db.store import subcategory_id
from hisaab.ingest.categorize import Categorizer, CatInput
from hisaab.ingest.parse_statement import parse_statement
from hisaab.privacy.vault import Vault

SENSITIVE_CATEGORIES = {"Health"}  # merchant name alone reveals something private
# Backstop so privacy doesn't hinge on the categorizer being right: a clinic mislabelled
# "Shopping" would otherwise reach the cloud by name. Not exhaustive.
SENSITIVE_MERCHANT_RX = re.compile(
    r"CLINIC|HOSPITAL|DIAGNOSTIC|PHARMA|MEDICAL|MEDICOS|CHEMIST|PATHOLOGY|PATHLAB|DENTAL|HEALTH",
    re.IGNORECASE,
)


@dataclass
class IngestReport:
    file: str
    status: str  # ingested | skipped
    txns: int = 0
    needs_review: int = 0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ingest_statement(
    conn: sqlite3.Connection, vault: Vault, path: str | Path, categorizer: Categorizer
) -> IngestReport:
    path = Path(path)
    sha = _sha256(path)
    if conn.execute("SELECT 1 FROM statements WHERE sha256 = ?", (sha,)).fetchone():
        return IngestReport(path.name, "skipped")

    st = parse_statement(path)
    acct_token = vault.tokenize(st.account_no_raw, "ACCT")
    vault.tokenize(st.holder_raw, "PERSON")

    tokens: list[str | None] = []
    for t in st.txns:
        if t.counterparty_kind == "person" and t.counterparty_raw:
            tokens.append(vault.tokenize(t.counterparty_raw, "PERSON"))
            if t.counterparty_vpa:
                vault.tokenize(t.counterparty_vpa, "VPA")
        else:
            tokens.append(t.counterparty_raw)  # merchants/banks are not personal data

    results = categorizer.categorize(
        [
            CatInput(
                key=str(i),
                narration=t.narration,
                channel=t.channel,
                direction=t.direction,
                counterparty_token=tok,
            )
            for i, (t, tok) in enumerate(zip(st.txns, tokens, strict=True))
        ]
    )

    with conn:  # one DB transaction per statement: all rows or none
        conn.execute(
            "INSERT OR IGNORE INTO accounts (bank_name, account_token) VALUES (?, ?)",
            (st.bank_name, acct_token),
        )
        account_id = conn.execute(
            "SELECT id FROM accounts WHERE account_token = ?", (acct_token,)
        ).fetchone()[0]
        cur = conn.execute(
            """INSERT INTO statements (account_id, source_file, sha256, period_start, period_end,
                                       opening_paise, closing_paise) VALUES (?,?,?,?,?,?,?)""",
            (
                account_id,
                st.source_file,
                sha,
                st.period_start.isoformat(),
                st.period_end.isoformat(),
                st.opening_paise,
                st.closing_paise,
            ),
        )
        statement_id = cur.lastrowid
        review = 0
        for t, tok, r in zip(st.txns, tokens, results, strict=True):
            if (
                t.counterparty_kind == "merchant"
                and t.counterparty_raw
                and (r.category in SENSITIVE_CATEGORIES or SENSITIVE_MERCHANT_RX.search(t.counterparty_raw))
            ):
                tok = vault.tokenize(t.counterparty_raw, "ORG")
            review += r.subcategory == "Needs Review"
            conn.execute(
                """INSERT OR IGNORE INTO transactions
                   (statement_id, txn_date, direction, amount_paise, balance_paise, channel,
                    narration_raw, ref_no, counterparty_raw, counterparty_token, counterparty_kind,
                    category_id, category_source, category_confidence)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    statement_id,
                    t.txn_date.isoformat(),
                    t.direction,
                    t.amount_paise,
                    t.balance_paise,
                    t.channel,
                    t.narration,
                    t.ref_no,
                    t.counterparty_raw,
                    tok,
                    t.counterparty_kind,
                    subcategory_id(conn, r.category, r.subcategory),
                    r.source,
                    r.confidence,
                ),
            )
    return IngestReport(path.name, "ingested", len(st.txns), review)


def ingest_folder(
    conn: sqlite3.Connection, vault: Vault, folder: str | Path, categorizer: Categorizer
) -> list[IngestReport]:
    return [ingest_statement(conn, vault, p, categorizer) for p in sorted(Path(folder).glob("*.pdf"))]
