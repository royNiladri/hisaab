# ADR-0001: Privacy boundary: tokenize identity, pass amounts through

**Status:** Accepted · **Date:** 2026-11-28

## Context
The agent's reasoning quality depends on a strong cloud model. The data is a family's bank
statements and contracts. We need the cloud model's reasoning without giving the cloud the family's identity.

## Decision
- Tokenize all **identity** data locally with stable, typed, HMAC-keyed tokens (`PERSON_`, `ACCT_`,
  `PAN_`, `VPA_` ...). Generalize **quasi-identifiers** (health merchants become `ORG_`).
- Pass **amounts, dates, categories and ordinary merchant names** through unchanged.
- Mask at four layers (data at rest, tool wrapper, graph node, egress guard). The guard fails closed to the local model.
- Rehydrate only the final answer, locally; keep graph state masked.

## Why amounts pass through
Bucketing amounts ("₹1k–5k") would force every aggregate to be computed locally and stop the
model from noticing things like "this EMI went up". Amounts on their own don't identify a
household. The residual risk is correlation by exact amounts, which we accept for this use case
and document in the threat model.

## Alternatives considered
- **Local-only (Ollama for everything):** maximum privacy, weaker reasoning on multi-step questions.
  Kept as `privacy_mode=local_only`, and the eval compares the two.
- **Mask the prompt only:** rejected. Tool results flow back into context, and that's where most leaks happen.
- **Bucket/perturb amounts:** rejected for now (see above). Revisit if this ever goes multi-tenant.

## Consequences
- The model sees `PERSON_3fa91c`, so the system prompt has to explain tokens.
- First-name-only mentions are a known gap (needs an alias table).
- Every new tool must mask its own output; the graph's second masking node is a backstop.
