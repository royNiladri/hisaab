# Findings, known gaps and next steps

What testing showed, including what doesn't work. All data is synthetic. Unless noted, numbers come from
single runs on an RTX 3070 (8 GB).

## Running models locally

- **Seeing the GPU isn't using it.** qwen3.5:9b first loaded 32/33 layers on the GPU. Flash attention plus a
  `q8_0` KV cache got all 33 on, and speed went from about 43 to 58 tokens/s in a short smoke test.
  Check `ollama ps`, not just `nvidia-smi`.
- **A schema checks shape, not truth.** With a bare prompt the model returned valid JSON that called a food
  delivery order `rent`. A prompt naming the categories scored 4/4 on a tiny check.
- **Containers are portable only up to the hardware.** Each machine still needs GPU support, enough WSL
  memory on Windows and its own model download.

## Categorizer (rules, then local model)

| Measure | Result |
|---|---|
| Subcategory accuracy, all 310 transactions | 93.5% |
| Local model only (255) | 92.2% |
| Rules only (55) | 100% |
| Parent category | 95.2% |
| `Health` recall | 100% |
| Sent to `Needs Review` | 1 |
| Ingestion time | 126 s |

- **Report the model separately.** Rules are near-perfect on what they match and flatter the overall score.
- **Self-reported confidence was a weak filter.** 20 errors, but only 1 transaction ended in `Needs Review`.
- **93.5% categorization isn't 93.5% right answers.** A few mislabelled rows make the grocery total wrong
  (93,157 instead of 98,718), and the agent states it with confidence. Running on true labels showed that the
  error is in categorization, not in the agent.
- **Constrain what you can.** A single `Category/Subcategory` enum rules out invalid pairs. It can't rule out
  valid but wrong ones: 6 outgoing household-help payments became `Income/Salary`. A "no income on debits"
  check isn't applied yet; if added, results should be reported before and after.
- **Fail loudly in idempotent pipelines.** If the local model is down, ingestion raises. Storing
  `Needs Review` would be permanent, because a re-run skips files it has already seen.

## Tracing is an egress path

- With plain autolog, a planted value in a bank narration was stored in span inputs. It didn't show in the
  trace list preview.
- **A redaction hook can fail open.** MLflow 3.18 logs a span processor's exception and exports the span
  unchanged, so the processor catches its own errors and withholds the content.
- **Inputs and outputs aren't the only copies.** One ingest recorded 1,536 `new_token` events: model output
  in fragments, which redacting outputs missed and a substring search wouldn't find. Events are now dropped.
- **A green test can be too weak.** The first fake model never streamed, so it passed with that hole open.
  The streaming and error tests were confirmed to fail without the fix.
- In a later check of 37 agent traces (487 spans), none of 366 searched strings was found.

## The agent: what fake models didn't catch

| Mode | Local-model categories | True categories | Median time per question |
|---|---|---|---|
| hybrid (Claude Haiku 5.5) | 4/5 SQL questions, approval ok | 5/5, approval ok | ~4 s |
| local_only (Qwen 3.5 9B) | 4/5 SQL questions, approval ok | 5/5, approval ok | ~18 s |

- Claude replies can be lists of blocks; converting one to a string showed raw blocks to the user. The
  number check still **passed**, because the right number was somewhere in the dump.
- Qwen with `reasoning` unset returned empty answers. With it off, it once passed the wrong tool argument and
  once invented a total without calling a tool. Turning it on fixed both in the rerun.
- The fallback to the local model **crashed** if Claude had already returned thinking blocks.
- **Tool results are prompts too.** The budget tool didn't say the rule was saved, so both models told the
  user it still needed approval.
- LangGraph runs tools on worker threads, which SQLite connections refuse by default. Fixed with
  `check_same_thread=False` and one lock.
- Tests can pass while the graph is broken if nothing builds the graph.

## Privacy

- **A leak test must be able to fail.** With input masking and the egress guard both disabled, it caught
  three planted values.
- **Typing variants got through.** Without the planted-value list, 11 of 22 variants would have reached the
  cloud unmasked and one account number only partly masked. Seven unmasked cases and the partial one are
  fixed. **Still open:** a first name alone, a reversed name, a never-seen name, a family member absent from
  statements, and addresses.
- **Tests can contaminate each other.** In one run, a lowercase ID looked blocked only because its uppercase
  form had just been stored in the vault. Planted values flatter results in the same way.
- **LangSmith could be switched on by one environment variable,** outside the egress guard. It is now forced off.
- **A privacy rule depended on model accuracy.** Health businesses were hidden only if categorized as health.
  A name-pattern backstop was added; its first version missed the health insurer. It is still partial, and
  it can over-mask.
- **Pseudonymized at the access boundary, not anonymized.** The ledger keeps raw columns; agent tools read a
  safe view. So both database files are private data.

## Document search

| Mode | Passed (3 document + 3 mixed questions, single runs) | Time per question |
|---|---|---|
| hybrid, before adding a loan-balance tool | 5/6 | 3-12 s |
| hybrid, after | 6/6 | 4-15 s |
| local_only, after | 5/6 (counted consultation fees as claimable) | 13-40 s |

- **Mask before indexing.** 19 chunks, none of the 22 planted values in the index. The local name detector
  added one name that appears in no statement.
- **"The index passes the guard" isn't "the index is clean".** The home address is in all three documents and
  in the index. Nothing looks for addresses, so search can send it to the cloud.
- **A missing tool, not a weak model.** No document states the outstanding loan balance, and the model asked
  for it instead of guessing. A deterministic estimate tool, added because that question failed, matches the
  generated ground truth. It assumes full disbursal and a fixed rate, which this loan letter doesn't promise.
- **"Not in what I retrieved" became "not in the document".** More than once, Claude said the letter doesn't
  state whether the loan is floating-rate. It does, in a section that search hadn't returned. The keyword
  check doesn't catch this.
- Citations aren't enforced. Hybrid keyword + vector search isn't built.

## Evals

See [EVALS.md](EVALS.md) for how to read a run.

- **Equal scores can hide different failures.** In the first run both modes scored 10/12 but failed different
  questions.
- **A leak check must not share answers with what it checks.** The app's guard runs without the planted
  values, as on real data. A second scan knows only those values and reads what was cleared for the cloud.
- **A gate has to be able to fail.** A test sends an unseen name past every masking layer and expects failure.
  A hybrid run that checked no payload also fails, because its zero would mean nothing.
- **Changing a check after seeing results needs both numbers.** Accepting equivalent wording moved the same
  saved answers from 10/12 to 11/12 in hybrid and left local_only at 10/12.
- **A pass can still be questionable.** One answer passed because the expected figure appeared as a
  conditional, below a different headline figure.

## Web chat

- **Rendering is an exit the egress guard never sees.** The answer has real names restored, then a browser
  draws it. In Edge, a chat panel holding hostile Markdown tried 4 outside image requests, even with the
  library's HTML sanitizing on; with the filter, none. The test rendered fixed text; no model was made to
  produce it.
- **The first filter had a hole** (`!![x](url)` stayed an image). A parametrized test caught it.
- **Check a UI library's defaults.** A "share" button would have posted the chat to a third party, and run
  history would have kept calls in the browser. Both are off.
- **Approval is a button, not a sentence.** Typing "yes" while a write is pending approves nothing.

## Open items

- [ ] Detect names in typed questions, plus a household alias table, for the open masking cases.
- [ ] Mask addresses in documents and typed questions.
- [ ] Integration test: a categorizer that always answers wrongly must still not expose health business names.
- [ ] The `masked:` status line misleads: it counts replacements in the question plus anything the second
      tool check caught, not tokens already in tool results. Show them separately and warn on the latter.
- [ ] A clinic paid by UPI is tokenized as `PERSON`, so the model can treat it as an individual.
- [ ] Don't report "not in the retrieved text" as "not in the document".
- [ ] Scoring checks numbers and phrases, not conclusions or citations. Repeat runs to measure variation.
- [ ] Decide whether the insurance question's expected answer should account for the 30-day filing window.
- [ ] Option to keep masked content in traces for synthetic-data debugging (off by default).
- [ ] The web chat has no login, handles one request at a time and isn't in the Docker app image.

## Next: an LLM judge with sampling

A second opinion on written answers (correctness, support from the evidence, citations). The exact checks
stay; the judge wouldn't decide pass or fail.

- A built-in judge that calls the provider itself would skip the egress guard. It needs a guarded call that
  sees only masked answers and masked evidence, skips judging if blocked, and logs scores to MLflow.
- Sampling: in evals, judge document and mixed questions plus failed checks, using a fixed rule so runs can
  be compared. In live use, off by default, with a sample rate and a daily limit.
- Compare it with hand-labelled answers before relying on it.
