"""Local-LLM name finder (NER) for free text. Plugs into PrivacyGateway(ner=...).

Needed because regex can't find names and the gazetteer only knows names it has
already seen. The health policy names the insured child, who never appears in a
bank statement. tests/test_privacy.py::test_unknown_name_needs_ner shows the gap.

Whatever this returns is written into the vault and then masked EVERYWHERE, for
good. A model that calls "Tenant" a person would blank that word out of every later
question and document. So results are filtered hard:
  * must occur in the input (a hallucinated name becomes a no-op)
  * at least two words, none of them a contract role word
The cost: single-word names are missed. Addresses are not looked for at all.

Alternative not used: Microsoft Presidio + spaCy (heavier install, no LLM).
"""

from __future__ import annotations

import re

from langchain_core.runnables import Runnable
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from hisaab.config import Settings
from hisaab.privacy.detectors import TOKEN_RX
from hisaab.privacy.gateway import NerFn

PROMPT = """List every full name of an individual human being that appears in the text below.
Do not include companies, insurers, lenders, buildings, places, job titles or contract roles
(such as Borrower, Tenant or Owner). Copy each name exactly as written. If there are none,
return an empty list.

Text:
{text}"""

NOT_NAME_WORDS = {
    "borrower", "co-borrower", "tenant", "owner", "landlord", "proposer", "insured", "member",
    "members", "family", "self", "spouse", "son", "daughter", "ltd", "limited", "insurance",
    "finance", "bank", "agreement", "policy", "loan",
}  # fmt: skip


class Names(BaseModel):
    names: list[str]


def _squash(text: str) -> str:
    return " ".join(text.lower().split())


def plausible_names(found: list[str], text: str) -> list[str]:
    haystack = _squash(text)
    out = []
    for name in (" ".join(n.split()) for n in found):
        words = name.lower().split()
        if len(words) < 2 or NOT_NAME_WORDS & set(words):
            continue
        if TOKEN_RX.search(name) or any(ch.isdigit() for ch in name):
            continue
        if re.search(rf"(?<!\w){re.escape(_squash(name))}(?!\w)", haystack):
            out.append(name)
    return list(dict.fromkeys(out))  # de-duplicate, keep order


def make_ner(settings: Settings, llm: Runnable | None = None) -> NerFn:
    """Errors propagate on purpose: without NER the index must not be built."""
    llm = llm or ChatOllama(
        model=settings.local_model,
        base_url=settings.ollama_base_url,
        temperature=0,
        reasoning=False,
        num_ctx=8192,
    ).with_structured_output(Names, method="json_schema")

    def find_names(text: str) -> list[str]:
        return plausible_names(llm.invoke(PROMPT.format(text=text)).names, text)

    return find_names
