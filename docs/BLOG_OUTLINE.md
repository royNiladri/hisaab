# Blog post outline (draft after the build, while it's fresh)

**Working titles**
- "The leak is in the tool result: privacy boundaries for ReAct agents"
- "My agent reasons in the cloud and never learns my name"

**Rule:** no employer names anywhere in the post.

**Rule:** no absolute privacy claims. The second title above overstates what is built; as of phase 3, some
typed names and addresses reach the cloud (see `JOURNAL.md`, "Leak check"). Rework it or fix the gaps first.

1. **Hook (150 words).** You want a smart model on your family's money. You don't want to send it
   your landlord's PAN. Most "mask PII" tutorials mask the prompt, but in an agent the tool results are the leak.
2. **The use case (200).** Four questions, from "where did the money go" to "should I prepay 2L".
   Include a screenshot of one answer.
3. **Architecture (400).** The trust-zone diagram; what crosses and what doesn't (the table from ARCHITECTURE.md).
4. **The ReAct loop as a graph (400).** Show the 40-line `build_graph`. Why hand-written over prebuilt.
5. **Four layers of masking (500).** View → tool wrapper → graph node → egress guard. Show the
   `test_unknown_name_needs_ner` failure as the reason NER exists. Fail-closed vs fail-open.
6. **SQL for numbers, RAG for prose (300).** Why not to embed bank statements.
7. **Observability (300).** Trace screenshot with the `privacy.route` attribute; one `local_fallback` trace.
8. **Evals (400).** Golden set from synthetic ground truth. Results table: hybrid vs local_only
   accuracy, leaks = 0, fallback count, cost per question.
9. **What I'd do next / honest limits (200).** Amount correlation, alias table, SQLCipher, multi-tenant.
10. **Repo link + "try it in 10 minutes".**

Collect while building: the phase summaries Claude Code writes, two trace screenshots, the eval table,
and one bug you hit (the POLICY regex re-matching its own token makes a good one).
