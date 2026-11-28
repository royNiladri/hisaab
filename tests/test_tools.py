"""Tool layer vs ground truth, using the OracleCategorizer so categorizer
accuracy can't hide a tool bug (and vice versa)."""

import json
from pathlib import Path

import pytest

from hisaab.db.store import connect, init_db
from hisaab.ingest.categorize import OracleCategorizer, RuleCategorizer
from hisaab.ingest.pipeline import ingest_folder
from hisaab.privacy.vault import Vault
from hisaab.tools import finance

DATA = Path("data")
pytestmark = pytest.mark.skipif(
    not (DATA / "ground_truth" / "facts.json").exists(), reason="run scripts/generate_synthetic_data.py first"
)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("db")
    conn = connect(d / "h.db")
    init_db(conn)
    vault = Vault(d / "vault.db", b"test-key-0123456789abcdef")
    reports = ingest_folder(conn, vault, DATA / "statements", OracleCategorizer())
    assert all(r.status == "ingested" for r in reports)
    assert all(
        r.status == "skipped" for r in ingest_folder(conn, vault, DATA / "statements", OracleCategorizer())
    )  # idempotent
    facts = json.loads((DATA / "ground_truth" / "facts.json").read_text())
    golden = {g["id"]: g for g in map(json.loads, open("eval/golden.jsonl"))}
    return conn, vault, facts, golden


def test_dining_august(env):
    conn, _, _, golden = env
    r = finance.spend_summary(conn, "subcategory", "2026-08", "2026-08", subcategory="Dining & Delivery")
    assert r["grand_total_inr"] == pytest.approx(golden["sql-01"]["expected_number"], abs=1)


def test_groceries_total(env):
    conn, _, _, golden = env
    r = finance.spend_summary(conn, "month", "2026-05", "2026-10", subcategory="Groceries")
    assert r["grand_total_inr"] == pytest.approx(golden["sql-02"]["expected_number"], abs=1)


def test_top_category_september(env):
    conn, _, _, golden = env
    r = finance.spend_summary(conn, "category", "2026-09", "2026-09")
    assert r["rows"][0]["key"] == golden["sql-03"]["expected_text"][0]


def test_person_queries_use_tokens(env):
    conn, vault, _, golden = env
    token = vault.tokenize("RAHUL KUMAR", "PERSON")
    r = finance.spend_summary(conn, "counterparty", counterparty=token)
    assert r["grand_total_inr"] == pytest.approx(golden["sql-04"]["expected_number"], abs=1)
    rows = finance.find_transactions(conn, counterparty=token)["rows"]
    assert rows and all(row["counterparty"] == token for row in rows)
    assert "RAHUL" not in json.dumps(rows)


def test_health_merchants_are_generalized(env):
    conn, _, _, _ = env
    r = finance.spend_summary(conn, "counterparty", category="Health")
    keys = [row["key"] for row in r["rows"]]
    assert not any("DIAGNOSTICS" in k or "ANITA" in k or "APOLLO" in k for k in keys)


def test_rules_only_baseline_leaves_long_tail_for_llm(env, tmp_path):
    conn = connect(tmp_path / "r.db")
    init_db(conn)
    vault = Vault(tmp_path / "v.db", b"test-key-0123456789abcdef")
    reports = ingest_folder(conn, vault, DATA / "statements", RuleCategorizer(conn))
    review = sum(r.needs_review for r in reports)
    total = sum(r.txns for r in reports)
    assert 0 < review < total  # rules catch the obvious, LLM must handle the rest


def test_tool_args_with_trailing_newlines_still_match(env):
    """Claude 4.5+ keeps trailing newlines in tool string params; tools must tolerate them."""
    conn, vault, _, golden = env
    token = vault.tokenize("RAHUL KUMAR", "PERSON")
    r = finance.spend_summary(conn, "counterparty", counterparty=token + "\n", direction="DR\n")
    assert r["grand_total_inr"] == pytest.approx(golden["sql-04"]["expected_number"], abs=1)
