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

## Phase 2: tracing

- **Tracing is an egress path.** With plain autolog, a synthetic canary in a narration was stored in the
  `RunnableSequence` and `ChatOllama` span inputs. "Only masked data is in state" never covered ingestion,
  which sees raw narrations. It was also absent from the trace preview, so a glance at the list view proves little.
- **A redaction hook can fail open.** MLflow 3.18 logs a span processor's exception and exports the span
  unchanged. The processor must catch its own errors and withhold the content.
- **Inputs and outputs aren't the only copies.** A full ingest recorded 1,536 `new_token` events: model output
  in fragments, which redacting outputs missed and a substring scan would not find. Events are now dropped and
  error descriptions cleared (via a private field, guarded by tests).
- **A green test can be too weak.** The fake chain never streamed, so it passed with the hole open. The new
  streaming and error tests were confirmed to fail without the fix.
- After the fix: full ingest, 12 traces, 0 events, none of 336 raw narrations/counterparty names (6+ characters)
  found. Token usage is still recorded.

## Phase 3: agent graph

Graph wiring (`make_agent_node`, router, `build_graph`) written by hand: about 16 minutes, three small errors
(`tool_call` vs `tool_calls`, `add_conditional_edge` vs `..._edges`, a placeholder path map). All tests were
green with the graph broken, because nothing called `build_graph` yet.

Single runs of the 5 SQL golden questions plus the approval case:

| Mode | LLM-categorized data | Correct labels | Median time per question |
|---|---|---|---|
| hybrid (Claude Haiku 5.5) | 4/5 SQL, approval ok | 5/5 SQL, approval ok | ~4 s |
| local_only (Qwen 3.5 9B) | 4/5 SQL, approval ok | 5/5 SQL, approval ok | ~18 s |

- **Separate the layers when measuring.** The one miss in both modes was grocery spend (93,157 vs 98,718): the
  categorizer, not the agent. Running on oracle labels showed this.
- **93.5% categorization isn't 93.5% right answers.** A few mislabelled rows made a headline total wrong, and the
  agent stated it with full confidence.
- **ToolNode runs tools on worker threads.** SQLite connections refused that. Fixed with `check_same_thread=False`
  plus one lock.
- **Fake models hid three bugs that live models showed:**
  1. Claude replies can be block lists; `str(content)` showed the user raw blocks. The golden check still
     **passed**, because the right number was somewhere in the dump.
  2. Qwen with `reasoning` unset returned empty final answers. With `False` it passed the wrong `direction`
     once and invented a rent total without calling a tool once. `True` fixed both in the rerun.
  3. The fallback to local **crashed** if Claude had already returned thinking blocks.
- **Tool results are prompts too.** The budget tool's result didn't say the rule was saved, so both models told
  the user it still needed approval; the local one also promised tracking that doesn't exist.
- **Check that the leak test can fail.** With `mask_input` and the guard both disabled, it caught three planted
  values. With only `mask_input` disabled, the guard rerouted to local (the test fails on the route).

### Questions to review later (skipped during the build)

1. Why prepend the system prompt on every model call instead of storing it in state?
   - My answer:
2. Why does `interrupt()` need a checkpointer, and why must database writes come after it?
   - My answer:

Reference answers: `docs/solutions/graph_reference.md`.

## Leak check (after phase 3)

- **`ask` traces:** 37 real traces, 487 spans: none of 366 searched strings (canaries, narrations, sensitive
  counterparties, questions, answers) found; 0 events. The redactor's default held.
- **LangSmith was a one-env-var bypass.** With `LANGSMITH_TRACING=true`, it reported tracing as enabled
  (flag checked only, nothing sent). It would sit outside the egress guard. Now forced off in `hisaab/__init__.py`.
- **Typing variants got through.** Without canaries, 11 of 22 cases would have reached the cloud unmasked, and a
  spaced account number was only partly masked. Fixed 7 unmasked cases plus the partial one (extra whitespace in
  names, lowercase PAN and loan number, hyphenated Aadhaar, 3-3-4 phone, spaced account).
- **Still open, 5 cases:** first name only, reversed name, never-seen name, family member absent from
  statements, address.
- **Test isolation matters here.** In the first run, lowercase PAN looked blocked only because the uppercase one
  had just been added to the vault. Canaries similarly flatter results on synthetic data.
- **A clean leak test means "no leak of what we planted, the way we typed it".**
- **Step limit:** one live Claude run hit `recursion_limit=12` (only 3 tool rounds). Calls weren't captured, so
  the cause is unknown; 5 reruns took 2 rounds. Limit is now 25, with a clear message instead of a traceback.

## Phase 4: document search (RAG)

Single runs of the 3 `rag-*` and 3 `hyb-*` golden questions:

| Mode | Passed | Time per question |
|---|---|---|
| hybrid, first run (no balance tool) | 5/6 | 3-12 s |
| hybrid, after adding `loan_outstanding` | 6/6 | 4-15 s |
| local_only, after adding it | 5/6 (`hyb-03` counted consultation fees as claimable) | 13-40 s |

- **Mask at write time.** 19 chunks, 0 of 22 canaries in the index. The local NER added exactly one name to the
  vault: the child, who appears in no statement. All 5 sample queries had the right section ranked first.
- **NER output is permanent**, because it goes into the vault. Filtered to names present in the text, with 2+ words
  and no role words.
- **"Index passes the guard" is not "index is clean".** The home address is in all three documents and in the
  index. Neither NER nor the guard looks for addresses, so retrieval can send it to the cloud. Deferred.
- **A missing tool, not a weak model.** No document states the outstanding balance. Claude asked for it instead of
  guessing. A deterministic tool, added because this question failed, matches ground truth. It assumes full
  disbursal and a fixed rate, which this loan's letter doesn't promise (staged disbursal, floating rate).
- **Keyword and number scoring is too lenient.**
  - `rag-02` passed while one Claude answer also said the letter doesn't state whether the loan is floating. It does
    (section 2, which wasn't in what that answer had retrieved). "Not in what I retrieved" became "not in the
    document". A later CLI run got it right.
  - `hyb-03` passed for Claude with "probably nothing, the 30-day filing window has closed", because the expected
    number appeared. That reading is arguably right as of today; the golden answer ignores the deadline.
- **Citations aren't enforced.** The local `hyb-01` answer named no source.
- Cut for time: hybrid keyword + vector search.

## Phase 5: evals and CI

`hisaab eval`, single run: both modes scored 10/12 (hybrid 6 s per question, local_only 26 s). 0 planted values
in 34 cloud payloads.

- **Equal scores, different failures.** Shared: the grocery total (a categorizer error). Hybrid only: `rag-03`,
  a scorer miss ("does not cover" vs "not covered"). Local only: `hyb-03`, a wrong answer. These were the
  results under the original scorer, which changed later (below).
- **A leak check must not share answers with the thing it checks.** The app's guard runs without the canaries,
  as on real data. A second scan knows only the canaries and reads what was cleared for the cloud.
- **A gate has to be able to fail.** A test sends a never-seen name through every layer and expects a failure.
  A hybrid run that checked no payload also fails, because its zero would mean nothing.
- **Changing a check after seeing results needs both numbers.** `rag-03` failed on wording. Listed equivalents
  are now accepted: the same saved answers go from 10/12 to 11/12 in hybrid and stay at 10/12 in local_only.
  The rerun's `rag-03` answer happened to use the old wording, so the rerun alone showed nothing about the fix.
- **Unknown cost is not zero.** The cost total is left out if any part is unknown. The hybrid rerun's estimate
  was $0.0125 for 12 questions (list prices, not billing).
- `hyb-03` passed again in that rerun while leading with "up to ₹4,140"; ₹2,540 appeared only as a conditional.
- The old `hisaab eval` command could not import `eval/` from the installed script, whatever the runner did.
- Evals write (the budget case), so they run on temporary copies of both databases.

## Phase 6: web chat

- **Rendering is an exit the egress guard never sees.** The answer has real names restored, then a browser draws
  it. In Edge, a chatbot holding hostile Markdown tried 4 outside image requests, with Gradio's
  `sanitize_html=True` on. After `safe_markdown`: none. The test is of the renderer with fixed text; no model
  was made to produce it.
- **The first filter had a hole.** `!![x](url)` lost one `!` and stayed an image. A parametrized test caught it.
- **Check a UI library's defaults.** The chat came with a "share" button (posts to Hugging Face), and
  `run_history` would keep calls in the browser. Both are off.
- **Approval is a button, not a sentence.** Typing "yes" while a write is pending approves nothing.
- The logic is in `ui/session.py` without Gradio, so CI tests it. The screen test is skipped in CI.
- In the live run, no outside requests were attempted by the app, and browser storage held no name.
- **The document answer was wrong again.** To the prepayment question, Claude added that the letter doesn't
  state whether the loan is floating-rate. It does, in a section that search didn't return. The same mistake
  appeared in phase 4, and the eval check for this question wouldn't catch it. A case for the judge, and
  maybe for returning the rate section with prepayment results.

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
- [x] Fixed the `db/store.py` docstring about sharing `hisaab.db`.
- [x] `ask` traces verified; `ARCHITECTURE.md` corrected (traces, layer independence, known gaps).
- [ ] Later: show masked content in `ask` traces instead of withholding all of it.
- [ ] After the build: NER on typed questions and a household alias table, for the 5 open cases.
- [ ] After the build: mask addresses in documents and typed questions.
- [x] Scorer accepts listed equivalent wording (`rag-02`, `rag-03`). It still can't check conclusions or citations.
- [x] Evals report an estimated cloud cost from list prices. How to read the results: `docs/EVALS.md`.
- [ ] Evals: repeat runs to see how much scores vary.
- [ ] `hyb-03`: decide whether the golden answer should account for the 30-day filing window.
- [ ] Answer the two phase 3 review questions.
- [ ] Prepayment question: stop "not in what I retrieved" being reported as "not in the document".
- [ ] UI: no login, one request at a time, and the Docker app image doesn't include it.
- [ ] UI and `ask`: the `masked:` line misleads. It counts replacements in the question plus anything the second
      tool check caught, not tokens already in tool results. "nothing new" doesn't mean nothing sensitive was sent.
      Show the two separately, and warn when the second check catches something.
- [ ] A clinic paid by UPI is tokenized as `PERSON`, so the model can treat it as an individual.

## Backlog (after the UI)

### LLM judge with sampling

A second opinion on written answers (correctness, support from the evidence, source citations). The exact
checks stay as they are; the judge doesn't gate anything.

- **Not MLflow's `make_judge` as is:** it calls the provider itself and skips the egress guard. Write a guarded
  call that logs to MLflow. It sees only masked answers and masked tool results, and skips judging if blocked.
  Update the "only `invoke_guarded` may call the cloud model" invariant to name it.
- **Sampling:** in evals, judge all document and mixed questions plus any failed check (a fixed rule, so runs
  compare). In `ask`, off by default; if enabled, a random rate such as 10% with a daily call limit.
- **Decide first:** whether evals may send masked local_only answers to the judge. Never from live local_only.
- **Trust:** hand-label the saved answers and compare before relying on it. That is still a small sample.
- **Cost estimate (29 Nov 2026, Sonnet 5.5 at $2 / $10 per million tokens, token sizes assumed):** about $0.011
  per call, $0.04 with input and output capped; about $0.18 per eval with selected judging. Building it: under
  $1 expected, limit 60 calls (about $2.40). Judging every live question would cost about 9 times the answer
  itself. Recheck prices, and measure the first 3 calls before continuing.
- Time estimate: about 25 minutes for evals only, 35 to 45 with sampling in `ask`.
