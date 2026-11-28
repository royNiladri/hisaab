# ADR-0002: SQL for numbers, RAG for prose

**Status:** Accepted · **Date:** 2026-11-28

## Context
"Chat with your bank statements" is often built by embedding statement PDFs and retrieving chunks.
Questions like "how much did we spend on groceries since May" need exact sums over hundreds of rows.

## Decision
- Parse statements **once** into SQLite (idempotent, balance-reconciled, integer paise).
- Categories and subcategories are rows in a `categories` table. Rules and budgets reference them.
- The agent answers numeric questions through **parameterized SQL tools** over `v_txn_safe`.
- **RAG** is used only for prose documents (loan sanction letter, policy, rent agreement), chunked by section.

## Why
- LLMs summing numbers out of retrieved text get them wrong, and you can't unit-test that.
- SQL answers are exact, cheap and covered by tests against ground truth.
- Retrieval of 4–8 chunks can't cover "all transactions in a 6-month window" anyway.

## Consequences
- We need a parser per bank format (adapter pattern). CSV export is preferred when a bank offers it.
- Hybrid questions ("how much of our diagnostics spend can we claim?") need both tools.
  That's a good showcase for the ReAct loop.
