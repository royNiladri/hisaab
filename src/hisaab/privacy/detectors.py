"""Regex detectors for Indian PII formats.

Regex is great for *structured* identifiers (PAN, Aadhaar, IFSC, VPA, phone).
It is useless for *names* in free text - that needs a dictionary of known
entities (the vault's gazetteer) and/or NER (local LLM or Presidio).

Tuning stance: for egress we prefer RECALL over precision. Masking a harmless
12-digit reference number costs nothing; leaking an account number is the
failure we care about. So the generic long-number rule is intentionally greedy.

Order matters: Aadhaar before phone, email before VPA (both contain '@').
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Tokens minted by the vault. Detectors must never re-detect an existing token
# (e.g. "Policy Number: POLICY_ab12cd" would otherwise match the POLICY rule).
TOKEN_RX = re.compile(r"\b(PERSON|PAN|AADHAAR|PHONE|EMAIL|VPA|IFSC|ACCT|LOAN|POLICY|ORG)_[0-9a-f]{6,10}\b")


@dataclass(frozen=True)
class Detector:
    entity: str
    pattern: re.Pattern
    group: int = 0  # which regex group holds the sensitive value


DETECTORS: list[Detector] = [
    Detector("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+\.[A-Za-z]{2,}\b")),
    Detector("VPA", re.compile(r"\b[A-Za-z0-9.\-_]{2,64}@[A-Za-z]{2,32}\b")),
    Detector("PAN", re.compile(r"(?i)\b[A-Z]{5}[0-9]{4}[A-Z]\b")),
    # account numbers typed in groups of four; before AADHAAR, which would take the first 12
    Detector("ACCT", re.compile(r"\b[0-9]{4}(?:[ \-][0-9]{4}){2}[ \-][0-9]{1,4}\b")),
    Detector("AADHAAR", re.compile(r"\b[2-9][0-9]{3}[\s\-]?[0-9]{4}[\s\-]?[0-9]{4}\b")),
    # explicit groupings (5-5 and 3-3-4): allowing a separator anywhere would eat dates
    Detector(
        "PHONE",
        re.compile(
            r"(?:\+91[\s\-]?)?\b(?:[6-9][0-9]{4}[\s\-]?[0-9]{5}|[6-9][0-9]{2}[\s\-][0-9]{3}[\s\-][0-9]{4})\b"
        ),
    ),
    Detector("IFSC", re.compile(r"(?i)\b[A-Z]{4}0[A-Z0-9]{6}\b")),
    Detector("LOAN", re.compile(r"(?i)\bLN[0-9]{6,12}\b")),
    Detector(
        "POLICY", re.compile(r"(?i)\bpolicy\s*(?:no|number)\b[:.\s]*([A-Z0-9][A-Z0-9/\-]{5,})"), group=1
    ),
    Detector("ACCT", re.compile(r"\b[0-9]{9,18}\b")),  # greedy on purpose (recall > precision)
]


def find_all(text: str, detectors: list[Detector] = DETECTORS) -> list[tuple[str, str, int, int]]:
    """Return (entity, value, start, end) for every match, non-overlapping, first detector wins."""
    taken: list[tuple[int, int]] = [m.span() for m in TOKEN_RX.finditer(text)]
    hits: list[tuple[str, str, int, int]] = []
    for d in detectors:
        for m in d.pattern.finditer(text):
            s, e = m.span(d.group)
            if any(s < te and e > ts for ts, te in taken):
                continue
            taken.append((s, e))
            hits.append((d.entity, m.group(d.group), s, e))
    return sorted(hits, key=lambda h: h[2])
