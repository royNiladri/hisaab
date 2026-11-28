"""OllamaCategorizer's guard rails, with a fake model (no Ollama needed)."""

import json

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import RunnableLambda

from hisaab.ingest.categorize import CatInput, LlmBatch, LlmItem, OllamaCategorizer


def _items(n):
    return [CatInput(f"k{i}", f"narration {i}", "UPI", "DR", None) for i in range(n)]


def _ids(messages):
    return [json.loads(line) for line in messages[1][1].splitlines()]


def _categorizer(fn, batch_size=25):
    return OllamaCategorizer("unused", "unused", batch_size=batch_size, llm=RunnableLambda(fn))


def test_matches_by_id_and_flags_missing_or_low_confidence():
    reply = LlmBatch(
        results=[
            LlmItem(id=2, label="Food/Groceries", confidence=0.2),
            LlmItem(id=0, label="Food/Dining & Delivery", confidence=0.9),
        ]
    )
    out = _categorizer(lambda _: reply).categorize(_items(3))
    assert [r.key for r in out] == ["k0", "k1", "k2"]
    assert out[0].subcategory == "Dining & Delivery"
    assert out[1].subcategory == out[2].subcategory == "Needs Review"


def test_unreadable_batch_is_split_and_only_the_bad_item_is_lost():
    def fake(messages):
        rows = _ids(messages)
        if any(r["narration"] == "narration 3" for r in rows):
            raise OutputParserException("bad json")
        return LlmBatch(results=[LlmItem(id=r["id"], label="Food/Groceries", confidence=0.9) for r in rows])

    out = _categorizer(fake, batch_size=8).categorize(_items(8))
    assert [r.subcategory for r in out].count("Needs Review") == 1
    assert out[3].subcategory == "Needs Review"


def test_ollama_down_raises_instead_of_storing_needs_review():
    def down(_):
        raise ConnectionError("ollama not running")

    with pytest.raises(ConnectionError):
        _categorizer(down).categorize(_items(2))
