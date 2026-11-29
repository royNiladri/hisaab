"""Index build and retrieval with fake embeddings and a fake NER model (no Ollama)."""

import json
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.runnables import RunnableLambda

from hisaab.config import Settings
from hisaab.privacy.egress import EgressGuard
from hisaab.privacy.gateway import PrivacyGateway
from hisaab.privacy.ner import Names, make_ner, plausible_names
from hisaab.privacy.vault import Vault
from hisaab.rag.index import IndexLeakError, build_index
from hisaab.rag.retriever import Retriever, load_retriever

DOCS = Path("data/docs")
pytestmark = pytest.mark.skipif(not DOCS.exists(), reason="run scripts/generate_synthetic_data.py first")
EMB = DeterministicFakeEmbedding(size=32)


@pytest.fixture
def env(tmp_path):
    vault = Vault(tmp_path / "v.db", b"test-key-0123456789abcdef")
    for name in ("ARJUN MEHTA", "PRIYA MEHTA", "SURESH IYER"):  # what statements would teach
        vault.tokenize(name, "PERSON")
    settings = Settings(vault_key="unused", chroma_dir=tmp_path / "chroma")
    facts = json.loads(Path("data/ground_truth/facts.json").read_text(encoding="utf-8"))
    return vault, settings, EgressGuard(vault, facts["canaries"])


def test_ner_filter_keeps_only_plausible_names():
    text = "Insured members: AARAV\nMEHTA (Son). The Tenant pays Kaveri Home Finance Ltd."
    found = ["AARAV MEHTA", "Neha Verma", "Tenant", "The Tenant", "Kaveri Home Finance Ltd", "AARAV"]
    assert plausible_names(found, text) == ["AARAV MEHTA"]


def test_index_is_masked_retrievable_and_rebuildable(env):
    vault, settings, guard = env
    assert load_retriever(settings) is None
    # the fake model "sees" the child's name in one chunk only
    fake = RunnableLambda(lambda p: Names(names=["AARAV MEHTA"] if "AARAV" in p else []))
    gateway = PrivacyGateway(vault, ner=make_ner(settings, llm=fake))

    n = build_index(DOCS, gateway, settings, guard, embeddings=EMB)
    assert build_index(DOCS, gateway, settings, guard, embeddings=EMB) == n  # no duplicates

    retriever = Retriever(settings, embeddings=EMB)
    stored = retriever.col.get()
    assert len(stored["ids"]) == n
    blob = json.dumps([stored["ids"], stored["documents"], stored["metadatas"]])
    assert guard.scan(blob) == []
    hits = retriever.search("prepayment charges", k=3)
    assert len(hits) == 3 and set(hits[0]) == {"doc", "section", "text", "distance"}


def test_a_dirty_chunk_stops_the_build_before_anything_is_stored(env):
    vault, settings, guard = env
    no_ner = PrivacyGateway(vault)  # the child's name is never found
    with pytest.raises(IndexLeakError) as error:
        build_index(DOCS, no_ner, settings, guard, embeddings=EMB)
    assert "AARAV" not in str(error.value)  # safe to log
    assert load_retriever(settings) is None
