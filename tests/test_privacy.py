import json

import pytest

from hisaab.privacy.detectors import find_all
from hisaab.privacy.egress import EgressGuard, PrivacyViolation
from hisaab.privacy.gateway import PrivacyGateway
from hisaab.privacy.vault import Vault

KEY = b"test-key-0123456789abcdef"


@pytest.fixture()
def vault(tmp_path):
    v = Vault(tmp_path / "vault.db", KEY)
    yield v
    v.close()


def test_tokens_are_stable_typed_and_keyed(tmp_path, vault):
    t1 = vault.tokenize("Rahul Kumar", "PERSON")
    t2 = vault.tokenize("  RAHUL   KUMAR ", "PERSON")  # normalization
    assert t1 == t2 and t1.startswith("PERSON_")
    other = Vault(tmp_path / "other.db", b"a-different-key-0000000")
    assert other.tokenize("Rahul Kumar", "PERSON") != t1  # keyed: no dictionary attack
    assert vault.reveal(t1) == "Rahul Kumar"


@pytest.mark.parametrize(
    "text,entity",
    [
        ("PAN BQKPM7316M on file", "PAN"),
        ("Aadhaar 4821 7730 9152", "AADHAAR"),
        ("call +91 98450 12345", "PHONE"),
        ("pay rahulk88@okaxis now", "VPA"),
        ("mail arjun.mehta.blr@examplemail.in", "EMAIL"),
        ("IFSC KAVB0001234", "IFSC"),
        ("loan LN00451209", "LOAN"),
        ("a/c 50100483920117", "ACCT"),
        ("Policy Number: SH/HLT/2026/0088123.", "POLICY"),
    ],
)
def test_detectors(text, entity):
    assert entity in {h[0] for h in find_all(text)}


def test_amounts_and_dates_pass_through():
    assert find_all("Spent 4357146.72 on 2026-10-05; EMI 39480.0") == []


def test_mask_and_rehydrate_roundtrip(vault):
    gw = PrivacyGateway(vault)
    vault.tokenize("RAHUL KUMAR", "PERSON")  # learned from statements
    src = "How much did I send to Rahul Kumar (rahulk88@okaxis)? My PAN is BQKPM7316M."
    masked = gw.mask_text(src)
    assert "Rahul" not in masked.text and "BQKPM7316M" not in masked.text and "okaxis" not in masked.text
    assert masked.counts["PERSON"] == 1 and masked.counts["PAN"] == 1
    assert gw.rehydrate(masked.text).replace("RAHUL KUMAR", "Rahul Kumar") == src


def test_mask_obj_masks_strings_keeps_numbers(vault):
    gw = PrivacyGateway(vault)
    tool_result = {"rows": [{"counterparty": "call 9741203344", "amount_inr": 6000.0}]}
    masked, counts = gw.mask_obj(tool_result)
    assert masked["rows"][0]["amount_inr"] == 6000.0
    assert "9741203344" not in json.dumps(masked)


def test_unknown_name_needs_ner(vault):
    """Regex + gazetteer cannot find a never-seen name. That's what the NER hook is for."""
    text = "Insured members: AARAV MEHTA (Son)"
    assert "AARAV" in PrivacyGateway(vault).mask_text(text).text  # known gap without NER
    gw = PrivacyGateway(vault, ner=lambda t: ["AARAV MEHTA"] if "AARAV" in t else [])
    assert "AARAV" not in gw.mask_text(text).text


def test_egress_guard_fails_closed(vault):
    vault.tokenize("SURESH IYER", "PERSON")
    guard = EgressGuard(vault, canaries=["BQKPM7316M"])
    guard.assert_clean("Total rent paid to PERSON_ab12cd was 192000.0")
    with pytest.raises(PrivacyViolation) as e:
        guard.assert_clean("Rent paid to Suresh Iyer")
    assert e.value.findings[0].kind == "vault"
    assert "Iyer" not in str(e.value)  # violation messages are safe to log
