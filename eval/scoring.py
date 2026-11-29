"""Deterministic scorers for the golden set. No LLM-as-judge needed for most of it:
the synthetic data gives exact answers, so we can check numbers and keywords.

LLM-as-judge (mlflow.genai scorers) is worth adding for answer *quality* later,
but an exact-match check you trust beats a fuzzy one you have to calibrate.
"""

from __future__ import annotations

import re

NUM_RX = re.compile(r"(?<![\w.])(?:₹|INR|Rs\.?)?\s*(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?)")


def numbers_in(text: str) -> list[float]:
    """Extract numbers, handling Indian grouping (1,23,456.00) and western (123,456)."""
    out = []
    for m in NUM_RX.finditer(text):
        try:
            out.append(float(m.group(1).replace(",", "")))
        except ValueError:
            pass
    return out


def score(case: dict, answer: str, interrupted_with: str | None = None) -> dict:
    """Returns {'pass': bool, 'reason': str}."""
    if "expected_interrupt" in case:
        ok = interrupted_with == case["expected_interrupt"]
        return {"pass": ok, "reason": f"interrupt={interrupted_with}"}
    if "expected_number" in case:
        target, tol = case["expected_number"], case.get("tolerance", 1.0)
        ok = any(abs(n - target) <= tol for n in numbers_in(answer))
        return {"pass": ok, "reason": f"want {target} ±{tol}, saw {numbers_in(answer)[:6]}"}
    if "expected_text" in case:
        low = answer.lower().replace("\u2019", "'")  # models often write a curly apostrophe
        # each entry is a phrase, or a list of equivalent phrases of which one must appear
        groups = [[g] if isinstance(g, str) else g for g in case["expected_text"]]
        missing = [g[0] for g in groups if not any(phrase.lower() in low for phrase in g)]
        return {"pass": not missing, "reason": f"missing {missing}" if missing else "all keywords"}
    return {"pass": False, "reason": "no expectation in case"}
