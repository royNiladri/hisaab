# CLAUDE.md: Hisaab

Privacy-first household finance agent. A learning project and public proof of work:
LangGraph ReAct agent + RAG + local PII masking + MLflow tracing + evals.
Built in one ~4.5 hour session. Read `docs/ARCHITECTURE.md` before changing anything.

## How Nil wants to work (follow this every time)

1. **Explain before you write.** For each change, say in a few lines: what pattern it is,
   why this choice over the obvious alternative, and one link to read (see `docs/LEARNING.md`).
2. **One phase at a time.** Finish a phase, run its acceptance check, summarise what was
   learned in 3 bullets (blog material), then stop and wait for "next".
3. **Nil writes the graph wiring himself** (`make_agent_node`, `build_graph` in
   `src/hisaab/agent/graph.py`). Review it, don't write it, unless he asks.
   The reference is in `docs/solutions/graph_reference.md`.
4. **Python is not his main language** (Java/TypeScript background). Point out idioms
   (dataclasses vs pydantic, Protocols, context managers, `Annotated` reducers) when they appear.
5. **Time-boxed.** If a phase runs 50% over, propose a cut instead of pushing on.

## Non-negotiable invariants (privacy)

- Raw PII never goes to the cloud model. Only `agent/llm.py::invoke_guarded` may call it,
  and it must run `EgressGuard.assert_clean` first and fail CLOSED (reroute to local).
- Agent tools read only the `v_txn_safe` view, never `transactions.*_raw`.
- Tool outputs are masked inside the tool wrapper (layer 2) AND by the
  `mask_tool_output` node (layer 3). Don't remove either "because the other covers it".
- `messages` in graph state stay masked. The rehydrated answer goes to `state["answer"]` only.
- RAG chunks are masked BEFORE embedding/storing. The index must pass EgressGuard.scan.
- Amounts, dates and categories pass through to the cloud (ADR-0001, a deliberate decision).
- Money is integer paise in SQL; tools return rupees as 2dp floats.
- Only synthetic data in the repo. `data/real/` is gitignored; never read it in tests.
- Never write employer names (current or past) in code, docs, README or blog drafts.

## Commands (Windows PowerShell, from repo root)

```powershell
uv sync --group dev                         # install; then COMMIT uv.lock (CI uses --locked)
Copy-Item .env.example .env                 # then set HISAAB_VAULT_KEY + ANTHROPIC_API_KEY
uv run python scripts/generate_synthetic_data.py
uv run pytest -q                            # must stay green
uv run ruff check . ; uv run ruff format .
uv run mlflow server --host 127.0.0.1 --port 5000   # or: docker compose up -d mlflow
docker compose up -d ollama                 # Ollama runs in Docker with the GPU
docker compose exec ollama ollama pull qwen3.5:9b
docker compose exec ollama ollama pull nomic-embed-text
uv run hisaab init ; uv run hisaab ingest
```

## Build phases (acceptance check in brackets)

| # | Phase | Time | Files | Done when |
|---|---|---|---|---|
| 0 | Setup | 20m | `.env`, Ollama, MLflow | `pytest` green (31 pass, 1 skip); MLflow UI opens |
| 1 | Local LLM categorizer | 45m | `ingest/categorize.py::OllamaCategorizer` | `hisaab ingest` works; accuracy vs `labels.csv` ≥ 85%, logged as an MLflow metric |
| 2 | Tracing on | 15m | `observability.py`, `cli.py` | categorizer calls appear as spans in MLflow |
| 3 | Agent graph (**Nil writes wiring**) | 75m | `agent/graph.py`, `cli.py::ask`, `tests/test_leak.py` | golden `sql-*` answered via CLI; budget rule pauses for approval; leak test green with a fake model |
| 4 | RAG | 40m | `privacy/ner.py`, `rag/index.py`, `rag/retriever.py` | index passes EgressGuard; `rag-*` and `hyb-*` answered with citations |
| 5 | Evals + CI | 30m | `eval/run_eval.py` | accuracy + leaks=0 logged for `hybrid` and `local_only`; CI green |
| 6 | Gradio + README screenshots (optional) | 20m | `ui/app.py`, `README.md` | trace screenshot + results table in README |

Cut order if behind: 6 → `local_only` comparison in 5 → hybrid search in 4. Never cut the leak test.

## Already built and tested (don't rewrite, extend)

- `scripts/generate_synthetic_data.py`: PDFs, ground truth, `eval/golden.jsonl`
- `ingest/parse_statement.py`: balance-reconciled PDF parser
- `ingest/pipeline.py`: idempotent ingestion, tokenization, health-merchant generalization
- `privacy/*`: vault (HMAC tokens), detectors, gateway, egress guard
- `tools/finance.py`, `tools/loan_calc.py`: deterministic tools, tested against ground truth
- `agent/tools.py`, `agent/llm.py`, privacy nodes in `agent/graph.py`

## Known gotchas

- Qwen 3.5 is a thinking model. For structured output (categorizer, NER) pass
  `reasoning=False` to `ChatOllama` so <think> text doesn't pollute the JSON.
- 8 GB VRAM: qwen3.5:9b (~6.6 GB) + nomic-embed-text fits with ~8K context. On OOM, use qwen3.5:4b.
- Claude Haiku 5.5: do NOT pass temperature/top_p/top_k (removed for this model). Assistant
  prefill and `thinking: {type: enabled, budget_tokens}` return 400 errors. Tool string args may
  keep trailing newlines: tools strip them (see `tools/finance.py::_clean`).
- Repo path has a space (`D:\AI Finance`). Quote paths in shell commands.
- LangGraph: an interrupted node re-runs from the top on resume. Side effects go after `interrupt()`.
