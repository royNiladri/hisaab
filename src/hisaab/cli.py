"""CLI entry point:  uv run hisaab --help

hisaab init           create DBs + taxonomy + seed rules
hisaab ingest         parse + categorize + store all statements (local only)
hisaab review         list transactions needing review; teach a rule
hisaab index-docs     build the masked RAG index (phase 4)
hisaab ask "..."      run the agent (phase 3), with human approval for writes
hisaab eval           run the golden set + leak check, log to MLflow (phase 6)
"""

from __future__ import annotations

import json

import typer
from rich.console import Console
from rich.table import Table

from hisaab.config import get_settings
from hisaab.db.store import connect, init_db
from hisaab.privacy.vault import Vault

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
) -> None:
    from hisaab.ingest.categorize import OllamaCategorizer, OracleCategorizer, RuleCategorizer
    from hisaab.ingest.pipeline import ingest_folder

    s, conn, vault = _open()
    init_db(conn)
    fallback = OracleCategorizer() if oracle else OllamaCategorizer(s.local_model, s.ollama_base_url)
    reports = ingest_folder(conn, vault, folder, RuleCategorizer(conn, fallback=fallback))
    t = Table("file", "status", "txns", "needs review")
    for r in reports:
        t.add_row(r.file, r.status, str(r.txns), str(r.needs_review))
    con.print(t)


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
    from hisaab.privacy.gateway import PrivacyGateway
    from hisaab.rag.index import build_index

    s, _, vault = _open()
    n = build_index(folder, PrivacyGateway(vault), s)  # phase 4: pass ner=find_names
    con.print(f"[green]Indexed {n} masked chunks[/]")


@app.command()
def ask(question: str, thread: str = "cli") -> None:
    """Phase 3. Uncomment once agent/graph.py is implemented."""
    raise typer.Exit(
        con.print(
            "[yellow]Implement agent/graph.py first (phase 3).[/] "
            "See docs/solutions/graph_reference.md for the run loop."
        )
        or 1
    )


@app.command()
def eval() -> None:  # noqa: A001
    """Phase 6: see eval/run_eval.py"""
    from eval.run_eval import main

    main()


@app.command()
def facts() -> None:
    """Print ground-truth facts (handy while building)."""
    con.print_json(json.dumps(json.load(open("data/ground_truth/facts.json"))["loan"]))


if __name__ == "__main__":
    app()
