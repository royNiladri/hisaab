"""Score stored categories against the generator's ground truth.

Scores what is actually in the DB, so it measures the whole workflow (rules + LLM),
and reports the LLM-only slice separately: rules are near-perfect by construction and
would otherwise flatter the model.

This reads narration_raw to join with the labels. It is a local offline check, not an
agent tool (those may only read v_txn_safe).
"""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CategorizerScore:
    metrics: dict[str, float]
    confusions: Counter  # (expected label, predicted label) -> count


def score_categorizer(
    conn: sqlite3.Connection, labels_csv: str | Path = "data/ground_truth/labels.csv"
) -> CategorizerScore:
    with open(labels_csv, encoding="utf-8") as fh:
        truth = {
            (r["txn_date"], r["narration"]): (r["category"], r["subcategory"]) for r in csv.DictReader(fh)
        }
    rows = conn.execute(
        """SELECT t.txn_date, t.narration_raw, t.category_source, p.name AS cat, s.name AS sub
           FROM transactions t
           JOIN categories s ON s.id = t.category_id
           JOIN categories p ON p.id = s.parent_id"""
    ).fetchall()

    hits: dict[str, list[bool]] = defaultdict(list)
    confusions: Counter = Counter()
    for r in rows:
        expected = truth.get((r["txn_date"], r["narration_raw"]))
        if expected is None:
            continue
        got = (r["cat"], r["sub"])
        ok = got == expected
        hits["accuracy"].append(ok)
        hits["accuracy_parent"].append(got[0] == expected[0])
        hits[f"accuracy_{r['category_source']}"].append(ok)
        hits["acc." + re.sub(r"[^A-Za-z0-9]+", "_", expected[0])].append(ok)
        if expected[0] == "Health":
            hits["health_recall"].append(got[0] == "Health")
        if not ok:
            confusions[("/".join(expected), "/".join(got))] += 1

    metrics = {k: sum(v) / len(v) for k, v in hits.items()}
    metrics["rows_scored"] = len(hits["accuracy"])
    metrics["rows_llm"] = len(hits.get("accuracy_llm", []))
    # a partial ingest must not look like a good score
    metrics["coverage"] = len(hits["accuracy"]) / len(truth) if truth else 0.0
    metrics["needs_review"] = sum(r["sub"] == "Needs Review" for r in rows)
    return CategorizerScore(metrics, confusions)
