"""Categorization: rules first, local LLM for the rest, humans teach new rules.

Why this order (cheapest + most reliable first):
  1. Rules (regex on narration / exact counterparty token): free, deterministic, explainable.
  2. Local LLM (Ollama) in a BATCH: handles the long tail ("ZEPTO" -> Groceries).
     Local because narrations contain PII, and this runs offline on the 3070 anyway.
  3. Low confidence -> "Uncategorized/Needs Review"; a user correction becomes a
     counterparty rule, so the same merchant never needs the LLM again.
This is a classic "workflow", not an agent: fixed steps, no model choosing what to do
next. Anthropic's "Building effective agents" argues for workflows wherever the
steps are known in advance. Use agents only where they aren't.
"""

from __future__ import annotations

import csv
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from hisaab.db.store import subcategory_id, taxonomy_for_prompt


@dataclass
class CatInput:
    key: str  # stable id within the batch (narration is fine)
    narration: str  # raw narration (local only)
    channel: str
    direction: str
    counterparty_token: str | None


@dataclass
class CatResult:
    key: str
    category: str
    subcategory: str
    source: str  # rule | llm | user
    confidence: float


class Categorizer(Protocol):
    def categorize(self, items: list[CatInput]) -> list[CatResult]: ...


class RuleCategorizer:
    def __init__(self, conn: sqlite3.Connection, fallback: Categorizer | None = None):
        self.conn = conn
        self.fallback = fallback
        self.rules = conn.execute(
            """SELECT r.match_field, r.pattern, p.name AS cat, s.name AS sub
               FROM category_rules r JOIN categories s ON s.id = r.category_id
               JOIN categories p ON p.id = s.parent_id ORDER BY r.priority, r.id"""
        ).fetchall()

    def _match(self, it: CatInput) -> CatResult | None:
        for r in self.rules:
            if r["match_field"] == "narration" and re.search(r["pattern"], it.narration):
                return CatResult(it.key, r["cat"], r["sub"], "rule", 1.0)
            if r["match_field"] == "counterparty_token" and it.counterparty_token == r["pattern"]:
                return CatResult(it.key, r["cat"], r["sub"], "rule", 1.0)
        return None

    def categorize(self, items: list[CatInput]) -> list[CatResult]:
        out: dict[str, CatResult] = {}
        rest: list[CatInput] = []
        for it in items:
            m = self._match(it)
            if m:
                out[it.key] = m
            else:
                rest.append(it)
        if rest and self.fallback:
            for r in self.fallback.categorize(rest):
                out[r.key] = r
        for it in rest:
            out.setdefault(it.key, CatResult(it.key, "Uncategorized", "Needs Review", "rule", 0.0))
        return [out[it.key] for it in items]


def add_user_rule(conn: sqlite3.Connection, counterparty_token: str, category: str, subcategory: str) -> None:
    """The learning loop: a correction becomes a high-priority rule."""
    conn.execute(
        "INSERT INTO category_rules (match_field, pattern, category_id, priority, source) "
        "VALUES ('counterparty_token', ?, ?, 10, 'user')",
        (counterparty_token, subcategory_id(conn, category, subcategory)),
    )
    conn.commit()


class OracleCategorizer:
    """Reads TRUE labels from the generator. Used in tests/evals to isolate the
    tool + agent layers from categorizer accuracy (measure one thing at a time)."""

    def __init__(self, labels_csv: str | Path = "data/ground_truth/labels.csv"):
        with open(labels_csv, encoding="utf-8") as fh:
            self.by_narration = {
                r["narration"]: (r["category"], r["subcategory"]) for r in csv.DictReader(fh)
            }

    def categorize(self, items: list[CatInput]) -> list[CatResult]:
        return [CatResult(i.key, *self.by_narration[i.narration], "rule", 1.0) for i in items]


# --------------------------------------------------------------------------- #
# PHASE 1 TODO: local LLM categorizer                                          #
# --------------------------------------------------------------------------- #
CATEGORIZE_PROMPT = """You categorize Indian bank transactions for a household budget.
Pick exactly one (category, subcategory) pair from this taxonomy:
{taxonomy}

Rules:
- Use the narration's merchant/payee and channel. UPI/POS food apps -> Food.
- Person-to-person UPI with no clear purpose -> Transfers / To Friends (DR) or From Friends (CR).
- If unsure, return Uncategorized / Needs Review with confidence below 0.5.
Return one result per input, keyed by its id."""


class OllamaCategorizer:
    """TODO(phase-1): implement with langchain_ollama.ChatOllama + .with_structured_output().

    Sketch:
        class Item(BaseModel): id: str; category: str; subcategory: str; confidence: float
        class Batch(BaseModel): results: list[Item]
        llm = ChatOllama(model=settings.local_model, base_url=settings.ollama_base_url, temperature=0)
        structured = llm.with_structured_output(Batch)
        # send ~25 items per call: ids + narration + channel + direction
        # validate every (category, subcategory) against TAXONOMY; invalid -> Needs Review
    Measure it: compare against data/ground_truth/labels.csv (accuracy per category),
    log the score to MLflow as a metric. That number goes in the blog post.
    """

    def __init__(self, model: str, base_url: str, batch_size: int = 25):
        self.model, self.base_url, self.batch_size = model, base_url, batch_size
        self.prompt = CATEGORIZE_PROMPT.format(taxonomy=taxonomy_for_prompt())

    def categorize(self, items: list[CatInput]) -> list[CatResult]:
        raise NotImplementedError("phase-1: implement OllamaCategorizer")
