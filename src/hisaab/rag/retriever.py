"""Retriever over the masked Chroma collection.

The RETRIEVER span makes RAG debuggable: was the answer wrong because retrieval
missed, or because generation ignored what it got? (Span content is currently
withheld by the trace redactor; timing and structure remain.)

Not built (cut for time): hybrid BM25 + vector search with reciprocal rank fusion.
"""

from __future__ import annotations

import mlflow

from hisaab.rag.index import COLLECTION, QUERY_PREFIX, embedder, open_client


class Retriever:
    def __init__(self, settings, embeddings=None):
        self.emb = embeddings or embedder(settings)
        self.col = open_client(settings).get_collection(COLLECTION)  # raises if not built

    @mlflow.trace(span_type="RETRIEVER")  # no-op unless tracing is set up
    def search(self, query: str, k: int = 4) -> list[dict]:
        vector = self.emb.embed_query(QUERY_PREFIX + query)
        r = self.col.query(query_embeddings=[vector], n_results=max(1, min(k, 8)))
        return [
            {"doc": m["doc"], "section": m["section"], "text": d, "distance": round(dist, 3)}
            for d, m, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0], strict=True)
        ]


def load_retriever(settings) -> Retriever | None:
    """None when the index hasn't been built; the search tool then says so."""
    if not settings.chroma_dir.exists():
        return None
    client = open_client(settings)
    if COLLECTION not in [col.name for col in client.list_collections()]:
        return None
    return Retriever(settings)
