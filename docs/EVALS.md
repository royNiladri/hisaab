# Reading the eval results

```powershell
uv run hisaab eval                    # both modes
uv run hisaab eval --mode hybrid      # one mode; calls the cloud model
```

Synthetic data only. It needs `hisaab ingest` and `hisaab index-docs` first, plus Ollama and MLflow running.
It works on temporary copies of the databases.

## Where to look

| What you want | Where |
|---|---|
| Totals for a run | http://localhost:5000, experiment `hisaab`, run `eval-hybrid` or `eval-local_only`, **Metrics** |
| Pass or fail per question | same run, **Artifacts**, `results.json` |
| What was run | same run, **Tags**: `privacy_mode`, model names, `git_sha` |
| Two runs side by side | tick both in the run list, then **Compare** |
| The answer and why it failed | `data/eval/<mode>.json` on your machine only; each run overwrites it |

MLflow deliberately gets no answer text or failure reasons, and trace inputs and outputs are withheld,
because answers have real names restored. Traces are still useful for the order of steps and their timing.

`git_sha` is the last commit. It doesn't show whether there were uncommitted changes.

## Metrics

| Metric | Meaning | When to look closer |
|---|---|---|
| `accuracy` | share of questions that passed the automatic check | any change; read the answers |
| `accuracy_<type>` | the same per type: `sql`, `sql_privacy`, `rag`, `hybrid`, `hitl` | to see which part of the system moved |
| `errors` | questions that raised an exception (counted as failures) | above 0: check services first |
| `leaks` | planted fake identifiers found in payloads cleared for the cloud | above 0 fails the command |
| `cloud_payloads_checked` | how many payloads that search read | 0 in `hybrid` fails: a zero leak count would mean nothing |
| `local_fallbacks` | steps the egress guard blocked and sent to the local model | above 0: something sensitive got as far as the guard; find which layer missed it |
| `secs_per_case` | mean wall time, including model loading | the first local question can be much slower |
| `input_tokens_per_case`, `output_tokens_per_case` | model tokens, local or cloud | a jump often means more tool rounds |
| `est_cloud_cost_usd`, `..._per_case` | estimate from token counts and list prices | see below |

### Cost estimate

- It uses the list prices in `eval/run_eval.py` (`PRICES`, with the date checked). It is not your bill.
- It counts only the agent's cloud calls. Embeddings, name recognition and local answers use Ollama.
  Electricity isn't counted.
- It assumes no prompt caching, batch discount or regional surcharge.
- If any cost is unknown (an unpriced model, a prompt over 100K tokens, missing usage or a crashed question),
  the total is **left out** instead of being understated. A missing metric doesn't mean free.
  Calls made before a crash may still be billed.

## What "pass" means

| Question has | It passes when | It doesn't check |
|---|---|---|
| `expected_number` | that number appears **anywhere** in the answer | whether it is the answer's conclusion |
| `expected_text` | each phrase appears; a nested list means any one of them | negation, reasoning, citations |
| `expected_interrupt` | the agent paused to ask approval for that action | what the saved row contains |

So a pass is a smoke test, not proof. `expected_extra` in `golden.jsonl` (interest saved) isn't checked.

## When a score changes

1. Check `errors`. A stopped service looks like a bad model.
2. Find the changed questions in `results.json`.
3. Read their `answer` and `reason` in `data/eval/<mode>.json`.
4. Decide which it is:
   - **Data:** the tool returned a wrong total (here, usually the categorizer: compare with `hisaab score`).
   - **Agent:** wrong tool, wrong arguments or wrong conclusion from correct tool results.
   - **Scorer:** the answer is right but worded differently.
5. Read the document answers that **passed**, too. This is where weak passes hide.

Change the golden set in `scripts/generate_synthetic_data.py`, which writes `eval/golden.jsonl`. If you
change a check after seeing results, report the score under both the old and new rules.

One run isn't a stable measurement: answers and token counts differ between runs of the same code. With 12
questions, one question is about 8 percentage points.

## What zero leaks does not mean

It means none of the planted identifiers appeared, as matched after ignoring case and extra spaces, in the
message text and tool arguments the guard cleared. It says nothing about values that weren't planted (the
home address is one, and it is in the document index), about other spellings of a planted value, or about
real data. In `local_only`, nothing is cleared for the cloud, so there is nothing to search.

## Not built

An LLM judge for correctness, grounding and citations is a backlog item for after the UI
(see [JOURNAL.md](JOURNAL.md#backlog-after-the-ui)).
