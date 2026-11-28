"""Parse a bank-statement PDF into typed rows. Deterministic: no LLM here.

Pattern: one *adapter* per bank format (this one handles the synthetic
"Kaveri Bank" layout). Real banks differ wildly; a production system keeps a
registry of adapters keyed by a fingerprint of the PDF header. Many Indian
banks also export CSV/XLS, which is easier and should be preferred when present.

Two cheap integrity checks make parsing trustworthy enough to build on:
  1. running-balance check: prev_balance - withdrawal + deposit == closing balance, every row
  2. statement check: opening + credits - debits == closing
If either fails we refuse to ingest. A wrong number in the DB poisons every
answer the agent gives, so refusing beats guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import pdfplumber

BUSINESS_HINTS = (
    " PVT",
    " LTD",
    " INDIA",
    "CLINIC",
    "DAYCARE",
    "PHARMACY",
    "DIAGNOSTICS",
    " GAS",
    "FIBERNET",
    "INSURANCE",
    "BANK",
    "FINANCE",
    " MF",
    " STN",
    "CINEMAS",
    "INTERNET",
    "MART",
)


class StatementIntegrityError(ValueError):
    pass


@dataclass
class ParsedTxn:
    txn_date: date
    narration: str
    ref_no: str
    direction: str  # DR | CR
    amount_paise: int
    balance_paise: int
    channel: str
    counterparty_raw: str | None
    counterparty_vpa: str | None
    counterparty_kind: str  # person | merchant | bank | unknown


@dataclass
class ParsedStatement:
    source_file: str
    bank_name: str
    account_no_raw: str
    holder_raw: str
    period_start: date
    period_end: date
    opening_paise: int
    closing_paise: int
    txns: list[ParsedTxn] = field(default_factory=list)


def to_paise(s: str) -> int:
    s = (s or "").replace(",", "").strip()
    return int(Decimal(s) * 100) if s else 0


def _d(s: str, fmt: str) -> date:
    return datetime.strptime(s.strip(), fmt).date()


def guess_kind(name: str) -> str:
    """Fail-closed heuristic: anything that might be a human is a 'person' (gets tokenized).

    'DR ANITA RAO CLINIC' is a business, but it contains a person's name AND reveals
    a health relationship (a quasi-identifier), so we treat it as a person too.
    """
    n = f" {name.upper()} "
    if n.strip().startswith("DR "):
        return "person"
    if any(h in n for h in BUSINESS_HINTS):
        return "merchant"
    words = name.split()
    if 2 <= len(words) <= 3 and all(w.isalpha() for w in words):
        return "person"
    return "merchant"


def parse_counterparty(narration: str) -> tuple[str, str | None, str | None, str]:
    """Return (channel, counterparty_name, vpa, kind) from a narration string."""
    parts = narration.split("/")
    head = parts[0]
    if head == "UPI" and len(parts) >= 6:
        name, vpa = parts[3], parts[5]
        return "UPI", name, vpa, guess_kind(name)
    if head == "POS":
        name = parts[-1]
        return "POS", name, None, "merchant"
    if head in ("NEFT", "IMPS", "RTGS") and len(parts) >= 4:
        name = parts[3]
        return head, name, None, guess_kind(name)
    if head == "ACH" and len(parts) >= 3:
        return "ACH", parts[2], None, "merchant"
    if head == "SI" and len(parts) >= 3:
        return "SI", parts[2], None, "merchant"
    if head == "ATM":
        return "ATM", "ATM", None, "bank"
    if narration.startswith("INT.PD"):
        return "INT", None, None, "bank"
    if "CHGS" in narration:
        return "CHG", None, None, "bank"
    return "OTHER", None, None, "unknown"


HEADER_RX = {
    "account_no": re.compile(r"Account No:\s*(\d+)"),
    "holder": re.compile(r"Account Holder:\s*(.+)"),
    "period": re.compile(r"Statement Period:\s*(\d{2}/\d{2}/\d{4})\s*to\s*(\d{2}/\d{2}/\d{4})"),
    "opening": re.compile(r"Opening Balance:\s*([\d,]+\.\d{2})"),
    "closing": re.compile(r"Closing Balance:\s*([\d,]+\.\d{2})"),
    "bank": re.compile(r"^(.+?) - Statement of Account", re.M),
}


def parse_statement(path: str | Path) -> ParsedStatement:
    path = Path(path)
    with pdfplumber.open(path) as pdf:
        texts = [p.extract_text() or "" for p in pdf.pages]
        rows: list[list[str]] = []
        for page in pdf.pages:
            for table in page.extract_tables():
                for row in table:
                    if not row or row[0] in (None, "Date"):
                        continue  # header (repeated on every page)
                    rows.append([(c or "").replace("\n", " ").strip() for c in row])

    first, last = texts[0], texts[-1]

    def grab(key: str, text: str) -> re.Match:
        m = HEADER_RX[key].search(text)
        if not m:
            raise StatementIntegrityError(f"{path.name}: header field '{key}' not found")
        return m

    p0, p1 = grab("period", first).groups()
    st = ParsedStatement(
        source_file=path.name,
        bank_name=grab("bank", first).group(1).strip(),
        account_no_raw=grab("account_no", first).group(1),
        holder_raw=grab("holder", first).group(1).strip(),
        period_start=_d(p0, "%d/%m/%Y"),
        period_end=_d(p1, "%d/%m/%Y"),
        opening_paise=to_paise(grab("opening", first).group(1)),
        closing_paise=to_paise(grab("closing", last).group(1)),
    )

    running = st.opening_paise
    for i, (dt, narration, ref, _vdt, wd, dep, bal) in enumerate(rows, start=1):
        w, d, b = to_paise(wd), to_paise(dep), to_paise(bal)
        if (w > 0) == (d > 0):
            raise StatementIntegrityError(f"{path.name} row {i}: exactly one of withdrawal/deposit expected")
        running = running - w + d
        if running != b:
            raise StatementIntegrityError(
                f"{path.name} row {i}: running balance {running} != printed {b} (bad parse?)"
            )
        channel, cp, vpa, kind = parse_counterparty(narration)
        st.txns.append(
            ParsedTxn(
                txn_date=_d(dt, "%d/%m/%y"),
                narration=narration,
                ref_no=ref,
                direction="DR" if w else "CR",
                amount_paise=w or d,
                balance_paise=b,
                channel=channel,
                counterparty_raw=cp,
                counterparty_vpa=vpa,
                counterparty_kind=kind,
            )
        )

    if running != st.closing_paise:
        raise StatementIntegrityError(f"{path.name}: rows don't reconcile to closing balance")
    return st
