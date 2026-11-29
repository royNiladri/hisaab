"""Token vault: reversible mapping raw PII <-> stable token, stored locally only.

Tokens are deterministic: token = TYPE_ + HMAC-SHA256(key, type:normalized)[:6]
  * Stable  -> the same person gets the same token in every request, so the cloud
              model can still reason ("you paid PERSON_7f3a91 four times").
  * Keyed   -> without the key you can't brute-force names back from tokens
              (a plain hash of "RAHUL KUMAR" is trivially reversible by dictionary).
  * Typed   -> the model knows PERSON_ from ACCT_ and reasons accordingly.

This is *pseudonymization*, not anonymization: the vault can reverse it, which is
exactly what rehydration needs. Keep vault.db out of backups you share, and use
SQLCipher for it beyond a demo.
Reading: NIST SP 800-188 / GDPR Art. 4(5) definitions of pseudonymisation.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import sqlite3
from pathlib import Path


def normalize(entity: str, raw: str) -> str:
    raw = raw.strip()
    if entity in ("EMAIL", "VPA"):
        return raw.lower()
    if entity in ("PHONE", "AADHAAR", "ACCT"):
        digits = re.sub(r"\D", "", raw)
        return digits[-10:] if entity == "PHONE" else digits
    return " ".join(raw.upper().split())


class Vault:
    def __init__(self, path: str | Path, key: bytes):
        if len(key) < 16:
            raise ValueError("Vault key must be >= 16 bytes")
        self._key = key
        # used from ToolNode worker threads; agent/tools.py serializes access
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS vault (
                   token        TEXT PRIMARY KEY,
                   entity       TEXT NOT NULL,
                   raw_norm     TEXT NOT NULL,
                   raw_display  TEXT NOT NULL,
                   UNIQUE (entity, raw_norm))"""
        )
        self._db.commit()

    def _mint(self, entity: str, norm: str, length: int) -> str:
        digest = hmac.new(self._key, f"{entity}:{norm}".encode(), hashlib.sha256).hexdigest()
        return f"{entity}_{digest[:length]}"

    def tokenize(self, raw: str, entity: str) -> str:
        norm = normalize(entity, raw)
        row = self._db.execute(
            "SELECT token FROM vault WHERE entity = ? AND raw_norm = ?", (entity, norm)
        ).fetchone()
        if row:
            return row[0]
        for length in (6, 8, 10):  # extend on the (astronomically rare) collision
            token = self._mint(entity, norm, length)
            if not self._db.execute("SELECT 1 FROM vault WHERE token = ?", (token,)).fetchone():
                self._db.execute(
                    "INSERT INTO vault (token, entity, raw_norm, raw_display) VALUES (?, ?, ?, ?)",
                    (token, entity, norm, raw.strip()),
                )
                self._db.commit()
                return token
        raise RuntimeError("token collision could not be resolved")

    def reveal(self, token: str) -> str | None:
        row = self._db.execute("SELECT raw_display FROM vault WHERE token = ?", (token,)).fetchone()
        return row[0] if row else None

    def gazetteer(self, entities: tuple[str, ...] = ("PERSON", "ORG")) -> list[tuple[str, str]]:
        """Known raw values -> token, longest first. Used to find names in free text."""
        q = f"SELECT raw_display, token FROM vault WHERE entity IN ({','.join('?' * len(entities))})"
        rows = self._db.execute(q, entities).fetchall()
        return sorted(rows, key=lambda r: len(r[0]), reverse=True)

    def all_raw_values(self) -> list[str]:
        return [r[0] for r in self._db.execute("SELECT raw_display FROM vault").fetchall()]

    def close(self) -> None:
        self._db.close()
