# Build journal: what we actually learned

Raw material for the blog post (see `BLOG_OUTLINE.md`). Reading list: `LEARNING.md`.
All data is synthetic. Numbers are from single runs on an RTX 3070 (8 GB) unless noted.

## Phase 0: setup

- **Seeing the GPU isn't using it.** qwen3.5:9b first loaded 32/33 layers on the GPU. Flash attention plus a
  `q8_0` KV cache got all 33 on, and speed went from about 43 to 58 tokens/s in a short smoke test.
  Check `ollama ps`, not just `nvidia-smi`.
- **A schema checks shape, not truth.** With a bare prompt the model returned valid JSON that called a Swiggy
  order `rent`. A prompt naming the categories scored 4/4 on a tiny check.
- **Containers are portable only up to the hardware.** Compose describes the service. Each machine still needs
  GPU support, enough WSL memory (it was capped at 4 GB) and its own model download.

## Phase 1: local categorizer (rules, then LLM)

| Measure | Result |
|---|---|
| Subcategory accuracy, all 310 transactions | 93.5% |
| LLM only (255) | 92.2% |
| Rules only (55) | 100% |
| Parent category | 95.2% |
| `Health` recall | 100% |
| Sent to `Needs Review` | 1 |
| Ingestion time | 126 s |

- **Report the model separately.** Rules are near-perfect on what they match and flatter the overall score.
- **Self-reported confidence was a weak filter.** 20 errors, but only 1 transaction ended in `Needs Review`.
- **Constrain what you can.** A single `Category/Subcategory` enum rules out invalid pairs. It can't rule out
  valid but wrong ones: 6 outgoing household-help payments became `Income/Salary`. A "no Income on debits"
  check is not applied yet; if added, report before and after, since this data prompted it.
- **Fail loudly in idempotent pipelines.** If Ollama is down, ingestion raises. Storing `Needs Review` would be
  permanent, because a re-run skips files it has already seen.

## Privacy

- **A privacy rule depended on model accuracy.** Health merchants were tokenized only if categorized `Health`.
  A name-pattern backstop was added. Its first version missed the health insurer.
- **The backstop is partial.** A health business with no keyword in its name still depends on the categorizer.
  It also over-masks (a "healthy" cafe would be hidden), which costs usefulness rather than privacy.
- **Pseudonymized at the access boundary, not anonymized.** `transactions` keeps `*_raw` columns; agent tools
  read `v_txn_safe`. So `hisaab.db` is private data too, even without `vault.db`.

## Testing

- `parametrize` turns one test function into one case per input (like JUnit `@ParameterizedTest`).
- **Know what a test doesn't prove.** `test_sensitive_merchants.py` checks the regex only. It would still pass
  if the pipeline stopped calling it.
- Injecting the model (`llm: Runnable | None`) lets the categorizer's failure paths run without Ollama.

## Open items

- [ ] Integration test: a categorizer that always says `Shopping`, temporary DBs, health names absent from `v_txn_safe`.
- [ ] Fix the `db/store.py` docstring: it says `hisaab.db` can be shared without the PII mapping, but it holds raw columns.
- [ ] Check whether MLflow traces capture raw questions and rehydrated answers (`observability.py` says they can't).
- [ ] `ARCHITECTURE.md` calls the four layers independent; the tool-wrapper and graph-node layers share one gateway.
