"""Build the document index: PDF -> sections -> MASK -> embed (local) -> Chroma.

Key decision: mask at WRITE time. Chunks are masked *before* they are embedded
and stored, so the vector store never holds raw PII, and retrieval can't leak
what isn't there. (Same idea as v_txn_safe: make the safe path the only path.)
Trade-off: embeddings of "PERSON_3fa91c" carry less meaning than "Suresh Iyer".
That's fine here because nobody searches a policy by the insured's name.

Chunking: structure-aware. These documents have numbered sections ("2. Rate of
Interest"), so one section = one chunk, with the heading kept in the chunk and
in metadata for citation. Fixed-size token windows would split a clause in half.
Rule of thumb: chunk on the document's own structure first, size limits second.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
import pdfplumber
from chromadb.config import Settings as ChromaSettings
from langchain_ollama import OllamaEmbeddings

from hisaab.privacy.gateway import PrivacyGateway

SECTION_RX = re.compile(r"^(\d+)\.\s+(.+)$", re.M)


@dataclass
class Chunk:
    doc: str
    section: str
    text: str

    @property
    def id(self) -> str:
        return f"{self.doc}::{self.section}"


def pdf_text(path: str | Path) -> str:
    with pdfplumber.open(path) as pdf:
        return "\n".join(p.extract_text() or "" for p in pdf.pages)


def chunk_by_sections(doc_name: str, text: str, max_chars: int = 1800) -> list[Chunk]:
    marks = list(SECTION_RX.finditer(text))
    chunks: list[Chunk] = []
    preamble = text[: marks[0].start()].strip() if marks else text.strip()
    if preamble:
        chunks.append(Chunk(doc_name, "0. Preamble", preamble[:max_chars]))
    for i, m in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        body = " ".join(text[m.start() : end].split())
        chunks.append(Chunk(doc_name, f"{m.group(1)}. {m.group(2).strip()}", body[:max_chars]))
    return chunks


COLLECTION = "docs"
# nomic-embed-text is trained with task prefixes: documents and queries need different ones
DOC_PREFIX, QUERY_PREFIX = "search_document: ", "search_query: "


class IndexLeakError(RuntimeError):
    pass


def open_client(settings):
    return chromadb.PersistentClient(
        path=str(settings.chroma_dir), settings=ChromaSettings(anonymized_telemetry=False)
    )


def embedder(settings):
    return OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_base_url)


def build_index(docs_dir: str | Path, gateway, settings, guard, embeddings=None) -> int:
    """Chunk, mask, verify, then embed and store. Rebuilds the collection from scratch."""
    chunks = [c for p in sorted(Path(docs_dir).glob("*.pdf")) for c in chunk_by_sections(p.stem, pdf_text(p))]
    if not chunks:
        raise ValueError(f"no PDF documents found in {docs_dir}")

    # pass 1: learn names from EVERY chunk, so a name found in one is masked in all of them,
    # including chunks where the model missed it
    if gateway.ner is not None:
        for c in chunks:
            for name in gateway.ner(c.text):
                gateway.vault.tokenize(name, "PERSON")

    # pass 2: mask text and labels (file names and headings come from the document too)
    masker = PrivacyGateway(gateway.vault, gateway.detectors)
    for c in chunks:
        c.doc, c.section, c.text = (masker.mask_text(v).text for v in (c.doc, c.section, c.text))

    # verify BEFORE anything is stored: a dirty chunk must never reach the index
    dirty = {c.id: f for c in chunks if (f := guard.scan("\n".join((c.doc, c.section, c.text))))}
    if dirty:
        summary = {cid: sorted({x.kind for x in found}) for cid, found in dirty.items()}
        raise IndexLeakError(f"index not built; the egress guard flagged: {summary}")

    emb = embeddings or embedder(settings)
    vectors = emb.embed_documents([DOC_PREFIX + c.text for c in chunks])
    client = open_client(settings)
    if COLLECTION in [col.name for col in client.list_collections()]:
        client.delete_collection(COLLECTION)  # no stale (possibly unmasked) chunks survive
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        embeddings=vectors,
        metadatas=[{"doc": c.doc, "section": c.section} for c in chunks],
    )
    return len(chunks)
