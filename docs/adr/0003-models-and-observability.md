# ADR-0003: Models (Claude Haiku 5.5 + Qwen 3.5 9B) and observability (MLflow)

**Status:** Accepted · **Date:** 2026-11-28

## Cloud model: Claude Haiku 5.5 (`claude-haiku-5-5`)
- Cheapest tier is fine: masked context is small and tools do the heavy lifting.
- Haiku 5.5 (Oct 2026) is listed at $0.10 / $0.50 per million input/output tokens for prompts
  under 100k tokens. A typical question here is ~3 calls × ~3k tokens, so roughly $0.002.
  The whole eval set costs a few cents.
- GPT-5 nano is similar in price ($0.05 / $0.40) and is the fallback via `HISAAB_CLOUD_PROVIDER=openai`.
  Haiku was picked for multi-step tool use and one fewer SDK. Both need prepaid API credit;
  a Claude Pro subscription does **not** include API access.

- Haiku 5.5 specifics: sampling params (temperature/top_p/top_k) are removed, so we don't send
  them; assistant prefill returns 400; tool string params can keep trailing newlines (tools strip).

## Local model: Qwen 3.5 9B (Q4_K_M, ~6.6 GB) on RTX 3070 (8 GB) via Ollama
- The current standard choice for 8 GB cards, with native tool calling. Fits alongside `nomic-embed-text`
  at ~8K context. Used for batch categorization, document NER, and the `local_only` /
  fail-closed fallback reasoner. Thinking mode off (`reasoning=False`) for structured output.
  `qwen3.5:4b` is the fallback if VRAM is tight.

## Local runtime: Ollama in Docker Compose
- On the RTX 3070 with desktop apps open, qwen3.5:9b at 8K context loaded 32/33 layers on the GPU with the default
  cache. With flash attention and a `q8_0` KV cache it loaded 33/33 (about 43 -> 58 tokens/s in a short smoke test).
  VRAM stays nearly full, so GPU-heavy apps can push layers back to the CPU.
- Pinned image, models in a named volume, NVIDIA GPU reservation, port bound to 127.0.0.1, `OLLAMA_NO_CLOUD=1`.
- **Why:** one reproducible, version-controlled definition next to the app and MLflow.
- **Trade-off:** portability stops at the GPU. The host needs NVIDIA drivers plus WSL2 (Windows) or the NVIDIA
  Container Toolkit (Linux). Containers can't use Apple GPUs, so on a Mac run Ollama natively; only
  `HISAAB_OLLAMA_BASE_URL` matters to the app. Model weights are downloaded once per machine.

## Observability: MLflow (self-hosted, Docker)
- One-line LangGraph autolog; traces, eval runs and metrics in one tool; a single container with SQLite backend.
- **Rejected:** Langfuse self-hosted (needs Postgres + ClickHouse + Redis + object storage: too
  heavy for a 4-hour build); LangSmith (hosted SaaS, so traces leave the machine, which conflicts with ADR-0001).
- Relevant beyond this project: MLflow is the tracing/eval layer on Databricks.
