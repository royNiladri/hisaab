"""Privacy gateway: mask before anything crosses to the cloud, rehydrate on the way back.

Where it sits in the LangGraph (see agent/graph.py):
    user text ──► mask_input ──► agent(cloud) ⇄ tools(local, raw) ──► mask_tool_output ──► agent
                                         └──► rehydrate (local) ──► user

The non-obvious part: in a ReAct loop, TOOL RESULTS are fed back into the model's
context. Masking only the user's prompt is not enough; most leaks happen on the
tool-result edge. So masking is a graph node on that edge, not a prompt wrapper.

Masking passes, in order:
  1. gazetteer: exact (case-insensitive) match on names already in the vault
     - e.g. counterparties learned from statements. Catches "send to Rahul Kumar".
  2. regex detectors: structured identifiers (PAN, Aadhaar, VPA, phone, ...)
  3. (optional) NER callback: names nobody has seen before (local LLM / Presidio)
Amounts, dates and categories pass through by design (ADR-0001).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .detectors import DETECTORS, TOKEN_RX, Detector, find_all
from .vault import Vault

NerFn = Callable[[str], list[str]]  # returns person names found in text


@dataclass
class MaskResult:
    text: str
    counts: Counter = field(default_factory=Counter)


class PrivacyGateway:
    def __init__(self, vault: Vault, detectors: list[Detector] = DETECTORS, ner: NerFn | None = None):
        self.vault = vault
        self.detectors = detectors
        self.ner = ner

    # ---- masking -------------------------------------------------------- #
    def mask_text(self, text: str) -> MaskResult:
        counts: Counter = Counter()
        out = text

        if self.ner is not None:
            for name in self.ner(out):
                self.vault.tokenize(name, "PERSON")  # register so the gazetteer pass catches it

        for raw, token in self.vault.gazetteer():
            words = r"\s+".join(map(re.escape, raw.split()))  # tolerate double spaces and newlines
            pattern = re.compile(rf"(?<![\w]){words}(?![\w])", re.IGNORECASE)
            out, n = pattern.subn(token, out)
            if n:
                counts[token.split("_")[0]] += n

        # first-name-only mentions ("send to Rahul") are a known gap: ambiguous by nature.
        # Production fix: a per-household alias table (Rahul -> PERSON_x) the user curates.

        hits = find_all(out, self.detectors)
        for entity, value, s, e in reversed(hits):  # replace right-to-left keeps offsets valid
            out = out[:s] + self.vault.tokenize(value, entity) + out[e:]
            counts[entity] += 1
        return MaskResult(out, counts)

    def mask_obj(self, obj: Any) -> tuple[Any, Counter]:
        """Recursively mask every string in a tool result (dicts/lists/tuples). Numbers pass."""
        total: Counter = Counter()

        def walk(x: Any) -> Any:
            if isinstance(x, str):
                r = self.mask_text(x)
                total.update(r.counts)
                return r.text
            if isinstance(x, dict):
                return {k: walk(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return type(x)(walk(v) for v in x)
            return x

        return walk(obj), total

    # ---- rehydration ---------------------------------------------------- #
    def rehydrate(self, text: str) -> str:
        """Swap tokens back to raw values. Runs locally, on the final answer only."""
        return TOKEN_RX.sub(lambda m: self.vault.reveal(m.group(0)) or m.group(0), text)
