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
import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field, ValidationError

from hisaab.db.store import TAXONOMY, subcategory_id, taxonomy_for_prompt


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
Inputs are JSON lines. Answer each with its id, a "Category/Subcategory" label and a confidence
from 0 to 1. Return exactly one result per input."""


LABELS: tuple[str, ...] = tuple(f"{c}/{s}" for c, subs in TAXONOMY.items() for s in subs)
NEEDS_REVIEW = ("Uncategorized", "Needs Review")
MIN_CONFIDENCE = 0.5  # self-reported by the model, not calibrated: a coarse filter only


class LlmItem(BaseModel):
    id: int
    # one enum of valid pairs: the decoder cannot produce e.g. Food/Rent
    label: Literal[LABELS]
    confidence: float = Field(ge=0, le=1)


class LlmBatch(BaseModel):
    results: list[LlmItem]


class OllamaCategorizer:
    """Batched categorization on the local model. Narrations are raw PII, so this
    must only ever talk to the local Ollama.

    Failure policy:
      * unreadable output  -> split the batch and retry; a single bad item -> Needs Review
      * item missing       -> Needs Review
      * Ollama unreachable -> raise. Ingestion is idempotent by file hash, so silently
        storing "Needs Review" would be permanent: a re-run would skip the statement.
    """

    def __init__(self, model: str, base_url: str, batch_size: int = 25, llm: Runnable | None = None):
        self.batch_size = batch_size
        self.prompt = CATEGORIZE_PROMPT.format(taxonomy=taxonomy_for_prompt())
        # `llm` is injectable so tests can pass a fake (no Ollama in CI)
        self.llm = llm or ChatOllama(
            model=model,
            base_url=base_url,
            temperature=0,
            reasoning=False,  # no <think> text mixed into the JSON
            num_ctx=8192,
            num_predict=4096,  # stops a runaway generation
        ).with_structured_output(LlmBatch, method="json_schema")

    def categorize(self, items: list[CatInput]) -> list[CatResult]:
        out: list[CatResult] = []
        for start in range(0, len(items), self.batch_size):
            out.extend(self._categorize_batch(items[start : start + self.batch_size]))
        return out

    def _categorize_batch(self, batch: list[CatInput]) -> list[CatResult]:
        # ids are positions in this batch: short, and easy for the model to echo back
        lines = "\n".join(
            json.dumps({"id": i, "direction": it.direction, "channel": it.channel, "narration": it.narration})
            for i, it in enumerate(batch)
        )
        try:
            reply: LlmBatch = self.llm.invoke([("system", self.prompt), ("human", lines)])
        except (OutputParserException, ValidationError):
            if len(batch) == 1:
                return [CatResult(batch[0].key, *NEEDS_REVIEW, "llm", 0.0)]
            mid = len(batch) // 2
            return self._categorize_batch(batch[:mid]) + self._categorize_batch(batch[mid:])

        by_id = {r.id: r for r in reply.results}  # match on id, never on list order
        out = []
        for i, it in enumerate(batch):
            r = by_id.get(i)
            if r is None or r.confidence < MIN_CONFIDENCE:
                out.append(CatResult(it.key, *NEEDS_REVIEW, "llm", r.confidence if r else 0.0))
            else:
                # assumption - no '/' in category or subcategory
                category, subcategory = r.label.split("/", 1)
                out.append(CatResult(it.key, category, subcategory, "llm", r.confidence))
        return out
