"""Gaps found by trying real-world typing variants, with no canaries to help (real data
has none). Each case uses a fresh vault: a value masked earlier would otherwise let the
guard catch a variant of it, and hide the gap.

Still NOT covered (needs NER or a household alias list): first name only, reversed
"Last, First", names never seen in a statement, and addresses.
"""

import os
import subprocess
import sys

import pytest

from hisaab.privacy.egress import EgressGuard
from hisaab.privacy.gateway import PrivacyGateway
from hisaab.privacy.vault import Vault


@pytest.fixture
def vault(tmp_path):
    v = Vault(tmp_path / "vault.db", b"test-key-0123456789abcdef")
    v.tokenize("RAHUL KUMAR", "PERSON")
    return v


@pytest.mark.parametrize(
    "value",
    [
        "Rahul  Kumar",
        "Rahul\nKumar",
        "bqkpm7316m",
        "ln00451209",
        "hdfc0001234",
        "4821-7730-9152",
        "984-501-2345",
        "5010 0483 9201 17",
    ],
)
def test_typing_variants_are_masked(vault, value):
    out = PrivacyGateway(vault).mask_text(f"check {value} please").text
    assert value.lower() not in out.lower()
    assert not any(ch.isdigit() for ch in out.replace(_token(out), ""))  # no digits left over


def _token(text):
    return next((w for w in text.split() if "_" in w), "")


@pytest.mark.parametrize("name", ["rahul   kumar", "Rahul\n\nKumar"])
def test_guard_sees_through_extra_whitespace(vault, name):
    assert EgressGuard(vault).scan(f"payment to {name}")


@pytest.mark.parametrize(
    "text",
    [
        '{"txn_date": "2026-09-19", "amount_inr": 1011.0, "month": "2026-09"}',
        "May 2026 to Oct 2026: 192000.0 over 6 payments, rate 8.65, 2026-05-01 2026-10-31",
        "months 2026-05 2026-06 2026-07, totals 7339.0 98718.0 703224.84",
    ],
)
def test_dates_and_amounts_still_pass_through(vault, text):
    assert PrivacyGateway(vault).mask_text(text).text == text
    assert EgressGuard(vault).scan(text) == []


def test_langsmith_stays_off_even_if_the_environment_asks_for_it():
    env = os.environ | {"LANGSMITH_TRACING": "true", "LANGCHAIN_TRACING_V2": "true"}
    code = "import hisaab.agent.graph; from langsmith import utils; print(utils.tracing_is_enabled())"
    # a fresh process: langsmith caches env lookups, so patching this one proves nothing
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
