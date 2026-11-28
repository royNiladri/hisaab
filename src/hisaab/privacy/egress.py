"""Egress guard: the last check before ANY payload leaves the machine.

The gateway *tries* to mask. The guard *verifies* it did, independently.
Defense in depth: two different mechanisms have to fail for a leak.

Checks on the fully-serialized outbound payload (messages + tool schemas):
  * canaries: values planted in the synthetic data that must never egress
  * every raw value currently in the vault (exact, case-insensitive)
  * regex detectors (anything PII-shaped that slipped through)

On a hit: raise PrivacyViolation. The caller (agent/llm.py) fails CLOSED by
rerouting that step to the local model, and records why on the trace span.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .detectors import DETECTORS, Detector, find_all
from .vault import Vault


class PrivacyViolation(RuntimeError):
    def __init__(self, findings: list[Finding]):
        self.findings = findings
        kinds = sorted({f.kind for f in findings})
        super().__init__(f"Blocked egress: {len(findings)} finding(s) of kind {kinds}")


@dataclass(frozen=True)
class Finding:
    kind: str  # canary | vault | regex:<ENTITY>
    preview: str  # redacted preview, safe to log: first 2 chars + length


def _redact(v: str) -> str:
    return f"{v[:2]}…({len(v)})"


class EgressGuard:
    def __init__(
        self, vault: Vault | None = None, canaries: Iterable[str] = (), detectors: list[Detector] = DETECTORS
    ):
        self.vault = vault
        self.canaries = [c for c in canaries if c]
        self.detectors = detectors

    def scan(self, payload: str) -> list[Finding]:
        low = payload.lower()
        found: list[Finding] = []
        for c in self.canaries:
            if c.lower() in low:
                found.append(Finding("canary", _redact(c)))
        if self.vault is not None:
            for raw in self.vault.all_raw_values():
                if len(raw) >= 4 and raw.lower() in low:
                    found.append(Finding("vault", _redact(raw)))
        for entity, value, _s, _e in find_all(payload, self.detectors):
            found.append(Finding(f"regex:{entity}", _redact(value)))
        return found

    def assert_clean(self, payload: str) -> None:
        findings = self.scan(payload)
        if findings:
            raise PrivacyViolation(findings)
