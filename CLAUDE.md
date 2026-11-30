# CLAUDE.md: Hisaab

Guidance for AI coding assistants (and a quick orientation for anyone else).

Privacy-focused household finance agent: LangGraph ReAct agent + RAG + local PII masking + MLflow tracing +
evals. **Beta, synthetic data only.** Read `docs/ARCHITECTURE.md` before changing anything.

## Non-negotiable invariants (privacy)

- Raw PII never goes to the cloud model. Only `agent/llm.py::invoke_guarded` may call it,
  and it must run `EgressGuard.assert_clean` first and fail CLOSED (reroute to local).
- Agent tools read only the `v_txn_safe` view, never `transactions.*_raw`.
- Tool outputs are masked inside the tool wrapper (layer 2) AND by the
  `mask_tool_output` node (layer 3). Don't remove either "because the other covers it".
- `messages` in graph state stay masked. The rehydrated answer goes to `state["answer"]` only.
- RAG chunks are masked BEFORE embedding/storing. The index must pass EgressGuard.scan.
- Amounts, dates and categories pass through to the cloud (ADR-0001, a deliberate decision).
- Anything that renders model output must not let it load remote content (`ui/session.py::safe_markdown`).
- Money is integer paise in SQL; tools return rupees as 2dp floats.
- Only synthetic data in the repo. `data/real/` is gitignored; never read it in tests.

These describe the design goal. Known gaps are listed in the README and `docs/FINDINGS.md`.

## Commands (PowerShell, from repo root)

```powershell
uv sync --group dev                         # add --extra ui for the web chat; commit uv.lock (CI uses --locked)
Copy-Item .env.example .env                 # then set HISAAB_VAULT_KEY + ANTHROPIC_API_KEY
uv run python scripts/generate_synthetic_data.py
uv run pytest -q                            # must stay green
uv run ruff check . ; uv run ruff format .
uv run mlflow server --host 127.0.0.1 --port 5000   # or: docker compose up -d mlflow
docker compose up -d ollama                 # Ollama runs in Docker with the GPU
docker compose exec ollama ollama pull qwen3.5:9b
docker compose exec ollama ollama pull nomic-embed-text
uv run hisaab init ; uv run hisaab ingest ; uv run hisaab index-docs
uv run hisaab eval                          # synthetic data only; calls the cloud model
```

## Never cut

The leak test (`tests/test_leak.py`) and the eval leak gate (`eval/run_eval.py`).

## Known gotchas

- Qwen 3.5 is a thinking model. For structured output (categorizer, NER) pass
  `reasoning=False` to `ChatOllama` so <think> text doesn't pollute the JSON. The agent uses
  `reasoning=True` (see `agent/llm.py::local_model`).
- 8 GB VRAM: qwen3.5:9b (~6.6 GB) + nomic-embed-text fits with ~8K context. On OOM, use qwen3.5:4b.
- Claude Haiku 5.5: do NOT pass temperature/top_p/top_k (removed for this model). Assistant
  prefill and `thinking: {type: enabled, budget_tokens}` return 400 errors. Tool string args may
  keep trailing newlines: tools strip them (see `tools/finance.py::_clean`).
- MLflow span processors fail open: see `observability.py` and `tests/test_trace_redaction.py`.
- If the repo path has spaces, quote paths in shell commands.
- LangGraph: an interrupted node re-runs from the top on resume. Side effects go after `interrupt()`.
