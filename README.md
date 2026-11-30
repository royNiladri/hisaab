# Hisaab: a privacy-first household finance agent

*Hisaab* (हिसाब / হিসাব): "the accounts".

> [!WARNING]
> **Beta learning project with known privacy leaks. Do NOT use it with real financial data.**
> Use only the synthetic data in this repo. Known problems today:
> - **Personal details in a typed question can reach the cloud model:** a first name alone, a reversed
>   "Last, First", a name that never appeared in a statement (including family members), or an address.
> - **Addresses in your documents are not masked.** Document search can send them to the cloud model.
>   Name detection in documents uses a local model: it can miss names, and ignores one-word names.
> - **Masking is pattern and lookup based.** The variants tested so far are not all the ways to write an
>   identifier, and the egress guard shares the same detectors and name list, so it can miss the same things.
> - **Name hiding at ingestion depends on heuristics.** Health businesses rely on the categorizer plus a
>   keyword list; other payees rely on the parser telling people apart from merchants.
> - **Exact amounts, dates, categories and ordinary merchant names are sent to the cloud** by design.
> - **Local data is not encrypted.** `data/hisaab.db` holds raw names and narrations; `data/vault.db` maps
>   tokens back to them.
>
> No security review has been done. Passing tests mean the tested cases passed, nothing more.

A LangGraph ReAct agent that answers questions about a household's money ("where did it go
this quarter?", "should I prepay ₹2L on the home loan?") using a cloud LLM for reasoning.
**The goal** is to do that without the cloud seeing names, account numbers or identity documents.
**It does not fully meet that goal yet** (see the warning above). Recognised PII is tokenized locally,
each outbound model payload is scanned first, and a canary-based leak test is part of the test suite.

> All data in this repo is synthetic. The generator plants fake PII so the privacy layer has something to catch.

## What it shows
- **ReAct agent in LangGraph**: a hand-written `StateGraph` with tool loop, human-approval interrupt and checkpointing
- **RAG** over loan / insurance / rent documents: section chunking, local embeddings, masked before indexing (addresses are not masked)
- **Privacy by architecture**: four masking layers, HMAC-keyed pseudonyms, a fail-closed egress guard, local fallback
- **SQL for numbers, RAG for prose**: idempotent, balance-reconciled statement ingestion into SQLite
- **Observability**: MLflow traces with custom `privacy.route` span attributes
- **Evals**: golden set with expected answers from synthetic ground truth, hybrid vs local-only comparison, planted-canary leak gate
- **Local web chat** (Gradio): approve or reject writes, and see the masked conversation the model works with

## Architecture
```text
Question -> mask_input -> agent (Claude Haiku) --tool call--> tools -> mask_tool_output -> egress guard
                             ^                                                               |
                             +---------------------------- clean ----------------------------+
                             |                                     violation -> local LLM fallback
                             v  (no more tool calls)
                  rehydrate locally -> Answer
```

Details: [architecture](docs/ARCHITECTURE.md) · [decision records](docs/adr) · [findings and known gaps](docs/FINDINGS.md) · [reading eval results](docs/EVALS.md)

## Results
`hisaab eval` on 29 Nov 2026: 12 questions on synthetic data, on an RTX 3070 (8 GB). The two rows come from
separate runs. [How to read the results](docs/EVALS.md).

| Mode | Automated score | Planted-value leaks | Local fallbacks | Mean time / question | Mean tokens / question (in / out) | Est. API cost / question |
|---|---|---|---|---|---|---|
| hybrid (Claude Haiku 5.5 + local masking) | 11/12 | 0 in 32 cloud payloads | 0 | 5 s | 8,062 / 463 | $0.0010 |
| local_only (Qwen 3.5 9B) | 10/12 | n/a (no cloud calls) | n/a | 26 s | 6,260 / 714 | no API calls |

**The scoring rule changed after the first run.** That run scored hybrid 10/12 and local_only 10/12. One
hybrid answer said the policy "does not cover" consultation fees, but the check wanted the words "not
covered". The check now accepts listed equivalents. Rescoring the same saved answers gives hybrid 11/12 and
local_only 10/12. The hybrid row above is a later rerun.

**A score hides a lot.** The checks only look for a number or phrases, so I also read the failed answers
and the document answers:
- Both modes miss the grocery total because the local categorizer mislabelled transactions. The agent's
  total matched in both modes and differs from ground truth.
- local_only `hyb-03` is a real error: it counted consultation fees as claimable.
- hybrid `hyb-03` passes weakly: the latest answer opens with "up to" the figure that includes possible
  consultation fees, says the claim deadline has likely passed, and gives the expected amount only as a
  conditional.
- The local `hyb-01` answer passes but cites no source.

Scores and token counts change between runs. Cost is an estimate from token counts and list prices
(checked 29 Nov 2026), not a bill.

"Planted-value leaks" searches every payload cleared for the cloud for the 22 fake identifiers planted by
the data generator. The agent's own guard is not given that list. Zero does **not** mean nothing can leak:
for example, the home address is not on the list, is in the document index and can reach the cloud model.

## Screenshots
Synthetic data. The chat shows the real (fake) name, restored locally. The panel below it shows that the
model worked with a token instead.

![Local chat with the masked conversation underneath](docs/images/ui.png)

The MLflow trace of that kind of question: every graph step and its timing, with inputs and outputs withheld.
The per-call cost shown there is MLflow's own estimate.

![MLflow trace with span inputs and outputs withheld](docs/images/trace.png)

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
uv run hisaab ask "How much did we spend on dining and food delivery in August 2026?"
uv run hisaab index-docs           # build the masked document index (run after ingest)
uv run hisaab ask "Are there any prepayment charges on my home loan?"
uv run hisaab eval                 # synthetic data only; needs ingest + index-docs, calls the cloud model
uv sync --group dev --extra ui     # Gradio, only needed for the web chat
uv run hisaab ui                   # http://127.0.0.1:7860, this machine only, no login
```

## Repo map
```
scripts/generate_synthetic_data.py  fake statements + documents + ground truth + golden set
src/hisaab/ingest/                  PDF parser (reconciled), categorizer (rules → local LLM), pipeline
src/hisaab/privacy/                 vault (HMAC tokens), detectors, gateway, egress guard, NER
src/hisaab/tools/                   SQL tools over v_txn_safe, loan math
src/hisaab/rag/                     section chunker, masked index, retriever
src/hisaab/agent/                   graph, tool wrappers, guarded model calls, prompts
src/hisaab/ui/                      web chat: session logic (tested) + Gradio screen
eval/                               golden set, scorers, eval runner
docs/                               architecture, decision records, findings, eval guide
```

## Limits (on purpose)
Exact amounts are sent to the model (ADR-0001). For the unintended gaps, see the warning at the top.
The vault is plain SQLite (use SQLCipher for real data). There's one bank-format adapter.

## License
[MIT](LICENSE). Provided as is, without warranty. It is not safe for real financial data.
