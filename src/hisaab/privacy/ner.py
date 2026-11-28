"""Local-LLM name finder (NER) for free text. Plugs into PrivacyGateway(ner=...).

Needed because regex can't find names and the gazetteer only knows names it has
already seen. The health policy names the insured child, who never appears in a
bank statement. tests/test_privacy.py::test_unknown_name_needs_ner shows the gap.

TODO(phase-4):
    class Names(BaseModel): names: list[str]
    llm = ChatOllama(model=settings.local_model, base_url=..., temperature=0).with_structured_output(Names)
    PROMPT = "List every full name of a real person in this text. Return [] if none. Text:\n{t}"
    def find_names(text) -> list[str]:
        out = llm.invoke(PROMPT.format(t=text)).names
        return [n for n in out if n.strip() and n.lower() in text.lower()]   # drop hallucinated names

The last line matters: a local model will sometimes "find" names that aren't in the
text. Keeping only substrings of the input turns a hallucination into a no-op.
Alternative: Microsoft Presidio + spaCy (heavier install, no LLM). Worth a paragraph
in the blog as the road not taken.
"""
