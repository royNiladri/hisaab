"""Parser + loan math checked against generator ground truth.

Requires: uv run python scripts/generate_synthetic_data.py  (CI does this first).
"""

import csv
import json
from pathlib import Path

import pytest

from hisaab.db.store import TAXONOMY, connect, init_db
from hisaab.ingest.parse_statement import parse_statement
from hisaab.tools.loan_calc import prepayment_impact

DATA = Path("data")
pytestmark = pytest.mark.skipif(
    not (DATA / "ground_truth" / "facts.json").exists(), reason="run scripts/generate_synthetic_data.py first"
)


def _facts():
    return json.loads((DATA / "ground_truth" / "facts.json").read_text())


def test_parser_roundtrips_every_row():
    labels = list(csv.DictReader(open(DATA / "ground_truth" / "labels.csv", encoding="utf-8")))
    txns = [t for f in sorted((DATA / "statements").glob("*.pdf")) for t in parse_statement(f).txns]
    assert len(txns) == len(labels)
    for t, lab in zip(txns, labels, strict=True):
        assert t.narration == lab["narration"]
        assert t.amount_paise == round(max(float(lab["withdrawal"]), float(lab["deposit"])) * 100)
        assert t.balance_paise == round(float(lab["balance"]) * 100)


def test_people_are_classified_as_person():
    txns = [t for f in sorted((DATA / "statements").glob("*.pdf")) for t in parse_statement(f).txns]
    kinds = {t.counterparty_raw: t.counterparty_kind for t in txns if t.counterparty_raw}
    for name in ("RAHUL KUMAR", "SURESH IYER", "LAKSHMI DEVI", "PRIYA MEHTA", "DR ANITA RAO CLINIC"):
        assert kinds[name] == "person", name
    assert kinds["SWIGGY"] == "merchant"


def test_labels_fit_taxonomy():
    subs = {(c, s) for c, ss in TAXONOMY.items() for s in ss}
    for lab in csv.DictReader(open(DATA / "ground_truth" / "labels.csv", encoding="utf-8")):
        assert (lab["category"], lab["subcategory"]) in subs


def test_schema_initializes(tmp_path):
    conn = connect(tmp_path / "h.db")
    init_db(conn)
    init_db(conn)  # idempotent
    assert conn.execute("SELECT COUNT(*) FROM category_rules").fetchone()[0] > 0
    cols = [r[1] for r in conn.execute("PRAGMA table_info(v_txn_safe)")]
    assert not any(c.endswith("_raw") for c in cols)  # the agent's view has no raw PII


def test_prepayment_matches_ground_truth():
    f = _facts()
    loan = f["loan"]
    r = prepayment_impact(loan["outstanding_after_2026_10_emi"], 8.65, f["emi"], 200000)
    assert r.months_saved == loan["months_saved_with_2L_prepay"]
    assert abs(r.interest_saved - loan["interest_saved_with_2L_prepay"]) < 1
