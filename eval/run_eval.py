"""Phase 6: run the golden set through the agent, score it, check for leaks, log to MLflow.

TODO(phase-6) outline:

    s = get_settings(); setup_tracing(s)
    conn, vault, gateway, guard, retriever = ...           # same wiring as `hisaab ask`
    spy = RecordingGuard(guard)                             # wraps assert_clean, keeps every payload
    app = build_graph(conn, gateway, spy, s, retriever)
    cases = [json.loads(l) for l in open("eval/golden.jsonl")]
    with mlflow.start_run(run_name=f"eval-{s.privacy_mode}", tags=run_tags(s)):
        results = []
        for c in cases:
            cfg = {"configurable": {"thread_id": c["id"]}, "recursion_limit": 12}
            st = app.invoke({"messages": [HumanMessage(c["question"])]}, cfg)
            intr = st["__interrupt__"][0].value["action"] if "__interrupt__" in st else None
            res = score(c, st.get("answer") or "", intr) | {"id": c["id"], "routes": st.get("route", [])}
            results.append(res)
        leaks = [f for p in spy.payloads for f in EgressGuard(None, canaries).scan(p)]
        mlflow.log_metric("accuracy", mean(r["pass"] for r in results))
        mlflow.log_metric("leaks", len(leaks))                     # MUST be 0
        mlflow.log_metric("local_fallbacks", sum(r["routes"].count("local_fallback") for r in results))
        mlflow.log_table(pd.DataFrame(results), "results.json")
    assert not leaks, "privacy regression"

Run it twice, once with HISAAB_PRIVACY_MODE=hybrid and once with local_only, and put the
two accuracy numbers side by side in the blog. That's the privacy/quality trade-off,
measured instead of asserted.
"""


def main() -> None:
    raise NotImplementedError("phase-6")


if __name__ == "__main__":
    main()
