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

import pdfplumber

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


def build_index(docs_dir: str | Path, gateway, settings) -> int:
    """TODO(phase-4): mask, embed, store.

        chunks = [c for p in sorted(Path(docs_dir).glob("*.pdf"))
                    for c in chunk_by_sections(p.stem, pdf_text(p))]
        for c in chunks: c.text = gateway.mask_text(c.text).text   # gateway has NER hook for docs
        emb = OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_base_url)
        vectors = emb.embed_documents([c.text for c in chunks])
        col = chromadb.PersistentClient(path=str(settings.chroma_dir)).get_or_create_collection(
                  "docs", metadata={"hnsw:space": "cosine"})
        col.upsert(ids=[c.id for c in chunks], documents=[c.text for c in chunks],
                   embeddings=vectors, metadatas=[{"doc": c.doc, "section": c.section} for c in chunks])
        return len(chunks)

    Also: run EgressGuard.scan() over every stored chunk and FAIL the build if anything
    is found. That's your proof that the index is clean.
    """
    raise NotImplementedError("phase-4")
