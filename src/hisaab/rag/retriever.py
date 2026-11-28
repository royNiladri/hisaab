"""Retriever over the masked Chroma collection.

TODO(phase-4):
    class Retriever:
        def __init__(self, settings):
            self.emb = OllamaEmbeddings(model=settings.embed_model, base_url=settings.ollama_base_url)
            self.col = chromadb.PersistentClient(path=str(settings.chroma_dir)).get_collection("docs")
        def search(self, query: str, k: int = 4) -> list[dict]:
            q = self.emb.embed_query(query)
            r = self.col.query(query_embeddings=[q], n_results=k)
            return [{"doc": m["doc"], "section": m["section"], "text": d, "distance": round(dist, 3)}
                    for d, m, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]

Wrap `search` with @mlflow.trace(span_type="RETRIEVER") so retrieved chunks
show up in the trace UI as a retriever span (this is what makes RAG debuggable:
"was the answer wrong because retrieval missed, or because generation ignored it?").

Stretch (only if time): hybrid search. Add a BM25 keyword score and merge with
reciprocal rank fusion. Exact terms like "prepayment" and "lock-in" benefit.
"""
