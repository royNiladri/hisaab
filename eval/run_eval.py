"""Run the golden set through the real agent, score it, check for leaks, log to MLflow.

    uv run hisaab eval                    # both modes, so they can be compared
    uv run hisaab eval --mode local_only

SYNTHETIC DATA ONLY. Answers (rehydrated, so they hold names) are written to
data/eval/ on this machine and are not logged to MLflow.

The leak gate is deliberately independent of the thing it tests:
  * the agent's guard gets NO canaries, because real data has none;
  * a second scan, which knows only the canaries, reads every payload the guard
    cleared for the cloud.
Zero means none of the planted values were found. It does not mean nothing leaked.
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
from contextlib import closing
from pathlib import Path

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from eval.scoring import score
from hisaab.agent.graph import build_graph
from hisaab.cli import RECURSION_LIMIT, _canaries
from hisaab.config import Settings, get_settings
from hisaab.db.store import connect
from hisaab.privacy.egress import EgressGuard
from hisaab.privacy.gateway import PrivacyGateway
from hisaab.privacy.vault import Vault

MODES = ("hybrid", "local_only")
GOLDEN = Path("eval/golden.jsonl")
MAX_APPROVALS = 3
# USD per million tokens (input, output), list prices checked 2026-11-29 at
# https://platform.claude.com/docs/en/about-claude/pricing. These Haiku 5.5 rates hold for
# prompts up to 100K tokens; longer ones cost more, so they are reported as unpriced.
PRICES = {"claude-haiku-5-5": (0.10, 0.50)}
PRICED_PROMPT_LIMIT = 100_000
# what goes to MLflow. Not `answer` or `reason`: both can quote text from the answer
LOGGED_COLUMNS = (
    "id",
    "type",
    "pass",
    "error",
    "routes",
    "secs",
    "input_tokens",
    "output_tokens",
    "cost_usd",
)


class RecordingGuard(EgressGuard):
    """The app's guard, remembering what it let through. invoke_guarded sends a payload
    to the cloud only if assert_clean returns, so a blocked one is never recorded."""

    def __init__(self, vault: Vault):
        super().__init__(vault)
        self.cleared: list[str] = []

    def assert_clean(self, payload: str) -> None:
        super().assert_clean(payload)  # raises on a violation
        self.cleared.append(payload)


def load_cases(path: Path = GOLDEN) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def copy_db(source: Path, target: Path) -> None:
    """SQLite's backup API: a consistent copy. The source is opened read-only."""
    uri = f"{Path(source).resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)


def cloud_cost(model: str, usage: list[dict], routes: list[str]) -> float | None:
    """Estimated USD for the cloud calls of one case (one usage entry per route entry).
    None means unknown, which must not read as free. No prompt caching or batch discount."""
    cloud = [u for u, route in zip(usage, routes, strict=True) if route == "cloud"]
    if not cloud:
        return 0.0
    if model not in PRICES or any(not 0 < u.get("input_tokens", 0) <= PRICED_PROMPT_LIMIT for u in cloud):
        return None
    per_in, per_out = PRICES[model]
    return sum(u["input_tokens"] * per_in + u.get("output_tokens", 0) * per_out for u in cloud) / 1e6


def run_case(app, case: dict, thread: str, cloud_model: str) -> dict:
    cfg = {"configurable": {"thread_id": thread}, "recursion_limit": RECURSION_LIMIT}
    record = {"id": case["id"], "type": case["type"], "routes": [], "error": "", "answer": ""}
    record |= {"input_tokens": 0, "output_tokens": 0, "cost_usd": None}
    started = time.perf_counter()
    try:
        state = app.invoke({"messages": [HumanMessage(case["question"])]}, cfg)
        interrupted_with = None
        for _ in range(MAX_APPROVALS):
            if "__interrupt__" not in state:
                break
            action = state["__interrupt__"][0].value["action"]
            interrupted_with = interrupted_with or action
            # approve only the write the case expects; reject surprises
            approved = action == case.get("expected_interrupt")
            state = app.invoke(Command(resume={"approved": approved, "by": "eval"}), cfg)
        usage = [m.usage_metadata or {} for m in state["messages"] if m.type == "ai"]
        record |= {
            "answer": state.get("answer") or "",
            "routes": state.get("route", []),
            "input_tokens": sum(u.get("input_tokens", 0) for u in usage),
            "output_tokens": sum(u.get("output_tokens", 0) for u in usage),
            "cost_usd": cloud_cost(cloud_model, usage, state.get("route", [])),
        }
        record |= score(case, record["answer"], interrupted_with)
    except Exception as e:  # one broken case must not hide the results of the others
        record |= {"pass": False, "reason": str(e)[:300], "error": type(e).__name__}
    record["secs"] = round(time.perf_counter() - started, 1)
    return record


def summarize(results: list[dict], cleared: list[str], canaries: list[str]) -> dict[str, float]:
    canary_scan = EgressGuard(None, canaries, detectors=[])  # knows the canaries and nothing else
    n = len(results)
    metrics = {
        "cases": n,
        "accuracy": sum(r["pass"] for r in results) / n,
        "errors": sum(bool(r["error"]) for r in results),
        "leaks": sum(len(canary_scan.scan(p)) for p in cleared),
        "cloud_payloads_checked": len(cleared),
        "local_fallbacks": sum(r["routes"].count("local_fallback") for r in results),
        "secs_per_case": sum(r["secs"] for r in results) / n,
        "input_tokens_per_case": sum(r["input_tokens"] for r in results) / n,
        "output_tokens_per_case": sum(r["output_tokens"] for r in results) / n,
    }
    costs = [r["cost_usd"] for r in results]
    if None not in costs:  # a partial total would understate the bill, so log nothing instead
        metrics["est_cloud_cost_usd"] = sum(costs)
        metrics["est_cloud_cost_usd_per_case"] = sum(costs) / n
    for kind in sorted({r["type"] for r in results}):
        of_kind = [r["pass"] for r in results if r["type"] == kind]
        metrics[f"accuracy_{kind.replace('+', '_')}"] = sum(of_kind) / len(of_kind)
    return metrics


def gate(mode: str, metrics: dict[str, float]) -> list[str]:
    """Privacy failures only. Accuracy is reported, not gated."""
    failures = []
    if metrics["leaks"]:
        failures.append(f"{mode}: {metrics['leaks']} planted value(s) found in cloud-bound payloads")
    if mode == "hybrid" and not metrics["cloud_payloads_checked"]:
        failures.append(f"{mode}: no cloud payload was checked, so 'zero leaks' would mean nothing")
    if mode == "local_only" and metrics["cloud_payloads_checked"]:
        failures.append(f"{mode}: a payload was cleared for the cloud in local-only mode")
    return failures


def evaluate_mode(
    settings: Settings, cases: list[dict], canaries: list[str], retriever
) -> tuple[list[dict], dict[str, float]]:
    """Runs on throwaway copies of both databases: the budget case writes a row."""
    with tempfile.TemporaryDirectory() as tmp:
        db, vault_db = Path(tmp) / "hisaab.db", Path(tmp) / "vault.db"
        copy_db(settings.db_path, db)
        copy_db(settings.vault_path, vault_db)
        conn = connect(db)
        vault = Vault(vault_db, settings.vault_key.get_secret_value().encode())
        try:
            guard = RecordingGuard(vault)
            app = build_graph(conn, PrivacyGateway(vault), guard, settings, retriever=retriever)
            results = []
            for case in cases:
                thread = f"eval-{settings.privacy_mode}-{case['id']}"
                record = run_case(app, case, thread, settings.cloud_model)
                mark = "PASS" if record["pass"] else "FAIL"
                print(
                    f"{settings.privacy_mode:10} {record['id']:8} {mark} {record['secs']:6.1f}s", flush=True
                )
                results.append(record)
            return results, summarize(results, guard.cleared, canaries)
        finally:  # Windows cannot delete an open file
            conn.close()
            vault._db.close()


def _usd(value: float | None) -> str:
    return "unknown" if value is None else f"${value:.4f}"


def main(modes: tuple[str, ...] = MODES) -> None:
    import mlflow

    from hisaab.observability import run_tags, setup_tracing
    from hisaab.rag.retriever import load_retriever

    base = get_settings()
    canaries = _canaries()
    if not canaries:
        raise SystemExit("No canaries found. Run scripts/generate_synthetic_data.py first.")
    for path in (base.db_path, base.vault_path):
        if not path.exists():
            raise SystemExit(f"{path} is missing. Run `hisaab init` and `hisaab ingest` first.")
    retriever = load_retriever(base)
    if retriever is None:
        raise SystemExit("No document index. Run `hisaab index-docs` first.")

    setup_tracing(base)  # default redactor: all span content withheld
    cases = load_cases()
    out_dir = base.data_dir / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    summaries = {}
    for mode in modes:
        settings = base.model_copy(update={"privacy_mode": mode})
        with mlflow.start_run(run_name=f"eval-{mode}"):
            mlflow.set_tags(run_tags(settings))
            results, metrics = evaluate_mode(settings, cases, canaries, retriever)
            mlflow.log_metrics(metrics)
            mlflow.log_table(
                {c: [str(r[c]) for r in results] for c in LOGGED_COLUMNS}, artifact_file="results.json"
            )
        (out_dir / f"{mode}.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        summaries[mode] = metrics
        failures += gate(mode, metrics)

    for mode, m in summaries.items():
        print(
            f"\n{mode}: accuracy {m['accuracy']:.0%} ({m['cases']} cases, {m['errors']} errors) | "
            f"planted-value leaks {m['leaks']} in {m['cloud_payloads_checked']} cloud payloads | "
            f"local fallbacks {m['local_fallbacks']} | {m['secs_per_case']:.0f}s per case | "
            f"tokens per case {m['input_tokens_per_case']:.0f} in, {m['output_tokens_per_case']:.0f} out | "
            f"estimated cloud cost {_usd(m.get('est_cloud_cost_usd'))}"
        )
    print(f"\nAnswers and reasons: {out_dir}")
    if failures:
        raise SystemExit("PRIVACY GATE FAILED\n" + "\n".join(failures))


if __name__ == "__main__":
    main()
