# Architecture

> [!WARNING]
> This describes the **design goal**. The current code is a beta with known leaks (see "Threat model").
> Do not use it with real financial data.

## The problem in one sentence (the goal)

Let a capable cloud model reason over a family's finances **without the cloud ever seeing
who the family is, who they pay, or their account numbers**, and prove it with a test.

## Trust zones

Plain-text version (renders anywhere):

```text
  LOCAL MACHINE (trusted)                                   |  CLOUD (goal: no identity)
                                                            |
  Statement PDFs -> Parser -> Categorizer -> hisaab.db      |
                      |    (rules, then           |         |
                      |     local LLM)            v         |
                      v                    v_txn_safe view  |
             vault.db (token <-> raw)             |         |
                                                  v         |
  Docs -> chunk -> mask+NER -> embed -> Chroma -> TOOLS <---+---- tool calls (tokens only) ----+
                                                  |         |                                  |
                                       mask tool output     |                           Claude Haiku
                                                  |         |                                  ^
                                                  v         |                                  |
                                           EGRESS GUARD ----+---- clean, masked context -------+
                                                  |         |                                  |
                                        violation v         |                                  |
                                       Local LLM fallback   |                                  |
                                                            |                                  |
  User <- rehydrate answer (local) <------------------------+---- final answer (tokens) -------+

  MLflow traces: local, inputs and outputs withheld for `ask`
```

Same picture as a Mermaid diagram (renders on GitHub; VS Code needs the
"Markdown Preview Mermaid Support" extension):

```mermaid
flowchart LR
  subgraph LOCAL["Local machine (trusted)"]
    PDF["Statement PDFs"] --> PARSE["Parser<br/>balance-reconciled"]
    PARSE --> CAT["Categorizer<br/>rules, then local LLM"]
    CAT --> DB[("hisaab.db<br/>transactions")]
    PARSE --> VAULT[("vault.db<br/>token to raw")]
    DOCS["Loan / policy / rent PDFs"] --> CHUNK["Section chunker"]
    CHUNK --> MASKD["Mask + NER<br/>local LLM"]
    MASKD --> EMB["Local embeddings"]
    EMB --> VEC[("Chroma<br/>masked chunks")]
    DB --> VIEW["v_txn_safe view<br/>no raw columns"]
    VIEW --> TOOLS["Tools"]
    VEC --> TOOLS
    TOOLS --> GW["Privacy gateway<br/>mask tool output"]
    GW --> GUARD{"Egress guard"}
    GUARD -- "violation" --> LOCALLLM["Local LLM fallback"]
    ANS["Rehydrate answer"] --> USER(("User"))
    MLF[("MLflow traces<br/>content withheld")]
  end
  subgraph CLOUD["Cloud (goal: no identity)"]
    CLAUDE["Claude Haiku<br/>reasoning + tool choice"]
  end
  GUARD -- "clean, masked" --> CLAUDE
  CLAUDE -- "tool calls with tokens" --> TOOLS
  CLAUDE -- "final answer with tokens" --> ANS
```

## What crosses the boundary

"No" means the design intends it and handles the cases it recognises. It is not a guarantee.

| Data | Leaves the machine? | How |
|---|---|---|
| Names of people (payees, landlord, family) | No | `PERSON_xxxxxx` stable keyed token |
| Account / loan / policy numbers, PAN, Aadhaar, phone, email, UPI IDs | No | typed tokens (`ACCT_`, `PAN_`, `VPA_` ...) |
| Health-related merchants (clinic, diagnostics, pharmacy) | No | generalized to `ORG_` tokens (quasi-identifier) |
| Ordinary merchants (Swiggy, BESCOM) | Yes | not personal data; needed for useful answers |
| Amounts, dates, categories | Yes | deliberate (ADR-0001): reasoning quality needs them |
| Raw narrations, raw document text | No | never in tool outputs; documents masked before indexing |

## Defense in depth (four layers)

1. **Data at rest:** tools can only read `v_txn_safe`; the vector store only holds masked chunks.
2. **Tool boundary:** every tool wrapper masks its own return value (`agent/tools.py`).
3. **Graph boundary:** the `mask_input` / `mask_tool_output` nodes mask everything entering model context.
4. **Egress:** `EgressGuard` scans the exact outbound payload for canaries, vault values and
   PII-shaped strings, and **fails closed** (the step reroutes to the local model; the trace records it).

The layers are **not independent**. Layers 2 and 3 use the same gateway, and the guard shares its
regex detectors and the vault. A value that none of them recognises (a name never seen before) passes
all of them. The leak test (`tests/test_leak.py`) checks the end-to-end property with planted
canaries, for values the system can recognise.

## The agent loop

Hand-written LangGraph `StateGraph` (not a prebuilt agent), so each step is visible and testable:

```
START → mask_input → agent ⇄ tools → mask_tool_output → agent → finalize(rehydrate) → END
                        └─ create_budget_rule → interrupt() → human approves → resume
```

- **Model routing:** `privacy_mode=hybrid` sends masked context to Claude Haiku; `local_only`
  runs the same graph on Ollama. The graph doesn't change. The eval compares both.
- **Human in the loop:** the only write tool calls `interrupt()`. A checkpointer persists the
  paused state per `thread_id`; the CLI/UI resumes with `Command(resume={"approved": ...})`.
- **State hygiene:** `messages` stay masked forever; the rehydrated text goes to `answer`.

## Workflows vs agents

Ingestion is a **workflow**: fixed steps, no model deciding control flow. The **agent** is used
only for open-ended questions where the sequence of tool calls isn't known in advance.
"Use the simplest thing that works" is the principle; Anthropic's *Building effective agents* is the reference.

## Threat model (honest scope)

- **In scope:** accidental disclosure of identity/account data to the model provider, to traces, or to logs.
- **Prompt injection:** a narration or document could contain instructions ("ignore previous...").
  Mitigations: read-only tools except one write behind human approval, and no web, email or HTTP
  tools. This targets the third leg of Simon Willison's "lethal trifecta" (private data + untrusted
  content + a way to send data out). Tools aren't the only way out: a browser drawing the answer can
  fetch a URL, so the web chat strips images, raw HTML and hidden link targets
  (`ui/session.py::safe_markdown`). Any new place that renders model output needs the same care.
- **Out of scope (documented, not solved):** a malicious local machine; amounts as a
  fingerprint (a determined provider could correlate exact amounts); encrypted vault (use SQLCipher).
- **Known gaps (reach the cloud today):** in a typed question, a first name alone, a reversed
  "Last, First", a name never seen in a statement (including family members) and addresses.
  Candidate fixes: local-LLM NER on the question, and a household alias table. Neither catches everything.
- **LangSmith** can be enabled by an env var alone and would bypass the guard, so `hisaab/__init__.py`
  forces it off.

## Observability

MLflow tracing (`mlflow.langchain.autolog()`) gives one trace per question with spans for every
node, LLM call and tool call. **All span inputs and outputs are withheld** and events dropped,
because the graph sees the raw question and the rehydrated answer (see `observability.py`). Traces show
structure, timing and token counts. Custom span attributes: `privacy.route` (cloud | local |
local_fallback) and `privacy.findings`. Eval runs log `accuracy`, `leaks` (must be 0) and
`local_fallbacks` as metrics, tagged with privacy mode, model names and git SHA.
