from pathlib import Path

import pytest

from hisaab.privacy.egress import EgressGuard
from hisaab.privacy.gateway import PrivacyGateway
from hisaab.privacy.vault import Vault
from hisaab.rag.index import chunk_by_sections, pdf_text

DOCS = Path("data/docs")
pytestmark = pytest.mark.skipif(not DOCS.exists(), reason="run scripts/generate_synthetic_data.py first")


def test_sections_become_chunks():
    chunks = chunk_by_sections("loan", pdf_text(DOCS / "home_loan_sanction_letter.pdf"))
    sections = [c.section for c in chunks]
    assert sections[0] == "0. Preamble"
    assert any("Part-Prepayment" in s for s in sections)
    prepay = next(c for c in chunks if "Part-Prepayment" in c.section)
    assert "no prepayment charges" in prepay.text


def test_masked_chunks_pass_egress_guard(tmp_path):
    """With known names in the vault + a NER stub, every chunk must come out clean."""
    vault = Vault(tmp_path / "v.db", b"test-key-0123456789abcdef")
    for n in ("ARJUN MEHTA", "PRIYA MEHTA", "SURESH IYER"):  # learned from statements
        vault.tokenize(n, "PERSON")
    gw = PrivacyGateway(vault, ner=lambda t: ["AARAV MEHTA"] if "AARAV" in t.upper() else [])
    guard = EgressGuard(vault, canaries=["BQKPM7316M", "AARAV MEHTA"])
    for pdf in DOCS.glob("*.pdf"):
        for c in chunk_by_sections(pdf.stem, pdf_text(pdf)):
            masked = gw.mask_text(c.text).text
            assert guard.scan(masked) == [], (c.id, guard.scan(masked))
