# Learning map: concept → where it lives → what to read → interview question

Read the "Start here" items before you begin (about 45 minutes total), and the rest when you reach each phase.

## Start here
- **Anthropic, *Building effective agents*** (workflows vs agents, when not to build an agent):
  https://www.anthropic.com/engineering/building-effective-agents
- **ReAct paper** (Yao et al., 2022). Read the abstract and Figure 1: https://arxiv.org/abs/2210.03629
- **LangGraph Graph API** (state, nodes, edges, reducers): https://docs.langchain.com/oss/python/langgraph/graph-api

---

## 1. ReAct loop as a graph
- **Code:** `agent/graph.py` (the agent ⇄ tools cycle + conditional edge)
- **Idea:** reason → act (tool call) → observe (tool result) → repeat until no tool call.
  In LangGraph that's a cycle with an exit edge, not a special "agent" class.
- **Read:** DeepLearning.AI *AI Agents in LangGraph* builds the loop by hand, then in LangGraph:
  https://www.deeplearning.ai/short-courses/ai-agents-in-langgraph/
- **Interview Q:** *How do you stop an agent looping forever?* (recursion_limit, a max-tool-calls
  counter in state, a router that ends on repeated identical tool calls)

## 2. State, reducers, message replacement
- **Code:** `AgentState` (`Annotated[list, operator.add]`), and `mask_input` returning a message with the **same id**
- **Idea:** each state key has a reducer that decides how a node's update merges in. `add_messages`
  appends, but **replaces by id**. That's how we overwrite the raw user message with the masked one.
- **Read:** the "Reducers" section of the Graph API page above.
- **Interview Q:** *Two parallel nodes update the same key: what happens?* (the reducer merges; without one, an error)

## 3. Human in the loop: checkpointer + interrupt
- **Code:** `agent/tools.py::create_budget_rule`, `docs/solutions/graph_reference.md` (run loop)
- **Idea:** `interrupt(payload)` suspends the run; state is persisted by the checkpointer under a
  `thread_id`; `Command(resume=value)` continues. The node **re-runs from its start** on resume.
- **Read:** https://docs.langchain.com/oss/python/langgraph/interrupts and
  https://docs.langchain.com/oss/python/langgraph/persistence
- **Interview Q:** *Why must side effects come after the interrupt call?*

## 4. Tool design
- **Code:** `tools/finance.py` (structured params, allowlisted group_by), `agent/tools.py` (docstrings = schema)
- **Idea:** tools are an API for a non-deterministic caller. Use enums over free text, small
  outputs, and clear errors. Structured params beat text-to-SQL on safety and evaluability.
- **Read:** Anthropic, *Writing effective tools for agents*: https://www.anthropic.com/engineering/writing-tools-for-agents
- **Interview Q:** *Text-to-SQL vs parameterized tools: when would you pick text-to-SQL?*

## 5. RAG: chunking, embeddings, retrieval
- **Code:** `rag/index.py` (section chunker, mask-before-embed), `rag/retriever.py`
- **Idea:** chunk on the document's own structure; keep section metadata for citations; trace
  the retriever span so you can tell retrieval misses apart from generation errors.
- **Read:** Pinecone, *Chunking strategies*: https://www.pinecone.io/learn/chunking-strategies/ ·
  Chroma docs: https://docs.trychroma.com/ · Ollama embedding model: https://ollama.com/library/nomic-embed-text
- **Interview Q:** *Answers are wrong. How do you tell whether retrieval or generation is at fault?*
  (log retrieved chunks; measure recall@k on a labelled set; check whether the answer is in the context)

## 6. "SQL for numbers, RAG for prose"
- **Code:** `ingest/pipeline.py` docstring, ADR-0002
- **Idea:** structured facts belong in a database you can query exactly; RAG is for meaning in
  unstructured text. Asking an LLM to sum figures out of PDF text is slow and unreliable, and you can't test it.
- **Interview Q:** *A PM wants "chat with your bank statements" via RAG. What do you push back on?*

## 7. Pseudonymization and tokenization
- **Code:** `privacy/vault.py` (HMAC-keyed, typed, stable tokens)
- **Idea:** stable tokens keep the data usable for reasoning ("paid X four times"); keyed hashing
  blocks dictionary reversal; this is pseudonymization (reversible), not anonymization.
  India's DPDP Act 2023 and GDPR Art. 4(5) both draw this distinction.
- **Read:** Microsoft Presidio (the "road not taken" for NER/anonymization): https://microsoft.github.io/presidio/
- **Interview Q:** *Why not plain SHA-256 of the name?*

## 8. Defense in depth, fail closed, canaries
- **Code:** `privacy/egress.py`, `agent/llm.py::invoke_guarded`, `tests/test_leak.py`
- **Idea:** separate mechanisms for *doing* (gateway) and *verifying* (guard); on doubt, degrade
  to local rather than leak. Canary values turn "we think it's safe" into a failing test.
- **Read:** OWASP Top 10 for LLM Apps (Sensitive Information Disclosure): https://genai.owasp.org/llm-top-10/ ·
  Simon Willison, *The lethal trifecta*: https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/
- **Interview Q:** *Your guard has false positives and users complain. What do you change, and what don't you?*

## 9. Observability for agents
- **Code:** `observability.py`, `_annotate_span` in `agent/llm.py`
- **Idea:** a trace is a tree of spans (graph → node → LLM/tool). Add domain attributes
  (route, findings) so you can filter traces by *why* something happened, not just latency.
- **Read:** MLflow LangGraph tracing: https://mlflow.org/docs/latest/genai/tracing/integrations/listing/langgraph/ ·
  MLflow Ollama tracing: https://mlflow.org/docs/latest/genai/tracing/integrations/listing/ollama/
- **Interview Q:** *What would you alert on for an agent in production?* (tool error rate, loop depth,
  fallback rate, token cost per request, eval score drift)

## 10. Evals
- **Code:** `eval/golden.jsonl` (generated with exact answers), `eval/scoring.py`, `eval/run_eval.py`
- **Idea:** synthetic data gives ground truth, so most checks are exact. Measure one layer at a
  time (`OracleCategorizer` isolates tools from categorizer accuracy). Track privacy as a metric (`leaks == 0`).
- **Read:** Hamel Husain, *Your AI product needs evals*: https://hamel.dev/blog/posts/evals/ ·
  Eugene Yan, *Patterns for building LLM-based systems*: https://eugeneyan.com/writing/llm-patterns/
- **Interview Q:** *How do you keep an eval set from going stale?*

## 11. Boring-but-senior engineering
- **Idempotent ingestion** (sha256 key) · **integrity checks** (balance reconciliation) ·
  **money as integers** · **typed config / 12-factor** (https://12factor.net/config) ·
  **one DB transaction per statement** · **uv** for reproducible envs (https://docs.astral.sh/uv/)
- **Interview Q:** *The same statement gets uploaded twice with a different filename. What happens?*

## Deeper, after this weekend
- LangChain Academy, *Intro to LangGraph* (free, ~4h): https://academy.langchain.com/courses/intro-to-langgraph
- Chip Huyen, *AI Engineering*: chapters on RAG, agents, evaluation (use it as a reference, not a cover-to-cover read)
