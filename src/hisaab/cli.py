"""CLI entry point:  uv run hisaab --help

hisaab init           create DBs + taxonomy + seed rules
hisaab ingest         parse + categorize + store all statements (local only)
hisaab score          categorizer accuracy vs ground truth, logged to MLflow
hisaab review         list transactions needing review; teach a rule
hisaab index-docs     build the masked RAG index (phase 4)
hisaab ask "..."      run the agent (phase 3), with human approval for writes
hisaab eval           run the golden set + leak check, log to MLflow (phase 5)
hisaab ui             local web chat (phase 6; needs the `ui` extra)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from hisaab.config import get_settings
from hisaab.db.store import connect, init_db
from hisaab.privacy.vault import Vault

# Windows pipes default to cp1252, which cannot print the rupee sign
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

app = typer.Typer(no_args_is_help=True, add_completion=False)
con = Console()


def _open():
    s = get_settings()
    s.data_dir.mkdir(parents=True, exist_ok=True)
    conn = connect(s.db_path)
    vault = Vault(s.vault_path, s.vault_key.get_secret_value().encode())
    return s, conn, vault


@app.command()
def init() -> None:
    s, conn, _ = _open()
    init_db(conn)
    con.print(f"[green]Initialized[/] {s.db_path} and {s.vault_path}")


@app.command()
def ingest(
    folder: str = "data/statements",
    oracle: bool = typer.Option(
        False, help="Use ground-truth labels instead of the LLM (isolates tool/agent testing)."
    ),
    trace: bool = typer.Option(True, help="Send redacted LLM traces to MLflow."),
) -> None:
    from hisaab.ingest.categorize import OllamaCategorizer, OracleCategorizer, RuleCategorizer
    from hisaab.ingest.pipeline import ingest_folder

    s, conn, vault = _open()
    init_db(conn)
    if trace and not oracle:  # the oracle makes no LLM calls, so there is nothing to trace
        from hisaab.observability import setup_tracing

        # inputs are raw narrations (withheld); outputs are only ids, labels and confidence
        setup_tracing(s, keep_outputs=True)
    fallback = OracleCategorizer() if oracle else OllamaCategorizer(s.local_model, s.ollama_base_url)
    reports = ingest_folder(conn, vault, folder, RuleCategorizer(conn, fallback=fallback))
    t = Table("file", "status", "txns", "needs review")
    for r in reports:
        t.add_row(r.file, r.status, str(r.txns), str(r.needs_review))
    con.print(t)


@app.command()
def score() -> None:
    """Categorizer accuracy vs ground truth (synthetic data only), logged to MLflow."""
    import mlflow

    from hisaab.ingest.evaluate import score_categorizer
    from hisaab.observability import run_tags

    s, conn, _ = _open()
    result = score_categorizer(conn)
    if not result.metrics["rows_scored"]:
        con.print("[red]Nothing to score.[/] Run `hisaab ingest` first.")
        raise typer.Exit(1)
    t = Table("metric", "value")
    for name, value in sorted(result.metrics.items()):
        t.add_row(name, f"{value:.0f}" if name.startswith(("rows", "needs")) else f"{value:.1%}")
    con.print(t)
    wrong = Table("expected", "predicted", "count")
    for (expected, got), n in result.confusions.most_common(10):
        wrong.add_row(expected, got, str(n))
    con.print(wrong)

    mlflow.set_tracking_uri(s.mlflow_tracking_uri)
    mlflow.set_experiment(s.mlflow_experiment)
    with mlflow.start_run(run_name="categorizer"):  # context manager: ends the run even on error
        mlflow.set_tags(run_tags(s))
        mlflow.log_metrics(result.metrics)
    con.print(f"[green]Logged to MLflow[/] {s.mlflow_tracking_uri}")


@app.command()
def review(limit: int = 20) -> None:
    _, conn, _ = _open()
    rows = conn.execute(
        """SELECT counterparty, COUNT(*) n, ROUND(SUM(amount_inr),2) total FROM v_txn_safe
           WHERE subcategory = 'Needs Review' GROUP BY counterparty ORDER BY n DESC LIMIT ?""",
        (limit,),
    ).fetchall()
    t = Table("counterparty (token)", "count", "total INR")
    for r in rows:
        t.add_row(str(r["counterparty"]), str(r["n"]), str(r["total"]))
    con.print(t)
    con.print("Teach a rule: [bold]hisaab teach <TOKEN> <Category> <Subcategory>[/]")


@app.command()
def teach(counterparty_token: str, category: str, subcategory: str) -> None:
    from hisaab.ingest.categorize import add_user_rule

    _, conn, _ = _open()
    add_user_rule(conn, counterparty_token, category, subcategory)
    con.print("[green]Rule added.[/] It applies to future ingests (re-categorize is a stretch goal).")


@app.command("index-docs")
def index_docs(folder: str = "data/docs") -> None:
    from hisaab.privacy.egress import EgressGuard
    from hisaab.privacy.gateway import PrivacyGateway
    from hisaab.privacy.ner import make_ner
    from hisaab.rag.index import build_index

    s, _, vault = _open()
    gateway = PrivacyGateway(vault, ner=make_ner(s))
    n = build_index(folder, gateway, s, EgressGuard(vault, _canaries()))
    con.print(f"[green]Indexed {n} masked chunks[/]")


def _canaries(path: str = "data/ground_truth/facts.json") -> list[str]:
    """Planted PII from the synthetic generator: extra tripwires for the egress guard.
    Real data has none, so the privacy layer must not depend on them."""
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh).get("canaries", [])
    except FileNotFoundError:
        return []


# Graph steps, not tool calls: each tool round is 3 steps, so 25 allows about 7 rounds.
# 12 allowed only 3, and a live run hit it.
RECURSION_LIMIT = 25


def _agent(trace: bool):
    """Settings + compiled graph, wired the same way for `ask` and `ui`."""
    from hisaab.agent.graph import build_graph
    from hisaab.privacy.egress import EgressGuard
    from hisaab.privacy.gateway import PrivacyGateway
    from hisaab.rag.retriever import load_retriever

    s, conn, vault = _open()
    if trace:
        from hisaab.observability import setup_tracing

        # default redactor: the graph sees the raw question and the rehydrated answer
        setup_tracing(s)
    graph = build_graph(
        conn, PrivacyGateway(vault), EgressGuard(vault, _canaries()), s, retriever=load_retriever(s)
    )
    return s, graph


@app.command()
def ui(
    port: int = 7860,
    trace: bool = typer.Option(True, help="Send traces to MLflow (all content withheld)."),
) -> None:
    """Local web chat on 127.0.0.1. Writes wait for the Approve button."""
    try:
        from hisaab.ui.app import launch
    except ModuleNotFoundError as e:
        if e.name != "gradio":
            raise
        con.print("The UI needs Gradio: uv sync --group dev --extra ui", markup=False)
        raise typer.Exit(1) from None
    s, graph = _agent(trace)
    launch(graph, s.privacy_mode, port)


@app.command()
def ask(
    question: str,
    thread: str = "cli",
    trace: bool = typer.Option(True, help="Send traces to MLflow (all content withheld)."),
) -> None:
    """Ask the agent. Writes pause for your approval."""
    from langchain_core.messages import HumanMessage
    from langgraph.errors import GraphRecursionError
    from langgraph.types import Command

    _, graph = _agent(trace)
    cfg = {"configurable": {"thread_id": thread}, "recursion_limit": RECURSION_LIMIT}
    try:
        state = graph.invoke({"messages": [HumanMessage(question)]}, cfg)
        while "__interrupt__" in state:
            pending = state["__interrupt__"][0].value
            approved = typer.confirm(f"Approve {pending}?", default=False)
            state = graph.invoke(Command(resume={"approved": approved, "by": "cli"}), cfg)
    except GraphRecursionError:
        con.print("[yellow]Stopped: too many tool calls without an answer. Try rephrasing.[/]")
        raise typer.Exit(1) from None

    # markup=False: model text may contain [brackets], which rich would treat as styling
    con.print(state["answer"], markup=False)
    kinds = sorted({k for e in state.get("privacy_events", []) for k in e if k not in ("node", "tool")})
    con.print(f"route: {' -> '.join(state.get('route', []))} | masked: {kinds or 'nothing'}", style="dim")


@app.command()
def eval(mode: str = typer.Option("both", help="hybrid, local_only or both.")) -> None:  # noqa: A001
    """Run the golden set + planted-value leak check, logged to MLflow (synthetic data only)."""
    # eval/ lives in the repo, not in the installed package; run from the repo root like every command
    sys.path.insert(0, str(Path.cwd()))
    from eval.run_eval import MODES, main

    if mode != "both" and mode not in MODES:
        raise typer.BadParameter(f"choose from both, {', '.join(MODES)}", param_hint="--mode")
    main(MODES if mode == "both" else (mode,))


@app.command()
def facts() -> None:
    """Print ground-truth facts (handy while building)."""
    con.print_json(json.dumps(json.load(open("data/ground_truth/facts.json"))["loan"]))


if __name__ == "__main__":
    app()
