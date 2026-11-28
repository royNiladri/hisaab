# Hisaab: a privacy-first household finance agent

*Hisaab* (हिसाब / হিসাব): "the accounts".

A LangGraph ReAct agent that answers questions about a household's money ("where did it go
this quarter?", "should I prepay ₹2L on the home loan?") using a cloud LLM for reasoning,
**without the cloud ever seeing names, account numbers or identity documents.**
PII is tokenized locally, every outbound payload is verified, and a canary-based leak test runs in CI.

> All data in this repo is synthetic. The generator plants fake PII so the privacy layer has something to catch.

## What it shows
- **ReAct agent in LangGraph**: a hand-written `StateGraph` with tool loop, human-approval interrupt and checkpointing
- **RAG** over loan / insurance / rent documents: section chunking, local embeddings, masked-before-indexing
- **Privacy by architecture**: four masking layers, HMAC-keyed pseudonyms, a fail-closed egress guard, local fallback
- **SQL for numbers, RAG for prose**: idempotent, balance-reconciled statement ingestion into SQLite
- **Observability**: MLflow traces with custom `privacy.route` span attributes
- **Evals**: golden set with exact answers from synthetic ground truth, hybrid vs local-only comparison, `leaks == 0` gate

## Architecture
```text
Question -> mask_input -> agent (Claude Haiku) --tool call--> tools -> mask_tool_output -> egress guard
                             ^                                                               |
                             +---------------------------- clean ----------------------------+
                             |                                     violation -> local LLM fallback
                             v  (no more tool calls)
                  rehydrate locally -> Answer
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · decisions: [docs/adr](docs/adr)

## Results
| Mode | Golden accuracy | Leaks | Local fallbacks | Cost / question |
|---|---|---|---|---|
| hybrid (Claude Haiku 5.5 + local masking) | _tbd_ | 0 | _tbd_ | _tbd_ |
| local_only (Qwen 3.5 9B) | _tbd_ | 0 | n/a | ₹0 |

_Trace screenshot goes here._

## Quickstart (Windows, PowerShell)
Prerequisites: [uv](https://docs.astral.sh/uv/), Docker Desktop (WSL2 backend on Windows) with an NVIDIA GPU for [Ollama](https://ollama.com). Without one (e.g. on a Mac), install Ollama natively, skip the `ollama` service and use `ollama pull`.
```powershell
uv sync --group dev
Copy-Item .env.example .env        # set HISAAB_VAULT_KEY and ANTHROPIC_API_KEY
docker compose up -d ollama
docker compose exec ollama ollama pull qwen3.5:9b
docker compose exec ollama ollama pull nomic-embed-text
uv run mlflow server --host 127.0.0.1 --port 5000   # UI at http://localhost:5000 (or docker compose up -d mlflow)
uv run python scripts/generate_synthetic_data.py
uv run pytest -q
uv run hisaab init
uv run hisaab ingest
uv run hisaab index-docs
uv run hisaab ask "If I prepay 2 lakh after the October EMI, how many months do I save?"
uv run hisaab eval
```

## Repo map
```
scripts/generate_synthetic_data.py  fake statements + documents + ground truth + golden set
src/hisaab/ingest/                  PDF parser (reconciled), categorizer (rules → local LLM), pipeline
src/hisaab/privacy/                 vault (HMAC tokens), detectors, gateway, egress guard, NER
src/hisaab/tools/                   SQL tools over v_txn_safe, loan math
src/hisaab/rag/                     section chunker, masked index, retriever
src/hisaab/agent/                   graph, tool wrappers, guarded model calls, prompts
eval/                               golden set, scorers, eval runner
docs/                               architecture, ADRs, learning map, blog outline
```

## Limits (on purpose)
Exact amounts are sent to the model (ADR-0001). First-name-only mentions aren't matched yet.
The vault is plain SQLite (use SQLCipher for real data). There's one bank-format adapter.
