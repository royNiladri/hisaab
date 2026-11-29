"""THE test for the blog post: no canary value ever reaches the cloud model.

Runs the real graph with a FAKE cloud model that records everything it is sent.
No API key or Ollama needed, so it runs in CI. It checks the end-to-end property
instead of trusting any single privacy layer.

Scope: names already in the vault, plus pattern-shaped identifiers. A name nobody has
seen before is NOT covered (needs NER, phase 4); see test_unknown_name_needs_ner.
"""

import json
from pathlib import Path

import pytest
from langchain_core.language_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.types import Command

import hisaab.agent.llm as llm
from hisaab.agent.graph import build_graph
from hisaab.config import Settings
from hisaab.db.store import connect, init_db
from hisaab.ingest.categorize import OracleCategorizer, RuleCategorizer
from hisaab.ingest.pipeline import ingest_folder
from hisaab.privacy.egress import EgressGuard
from hisaab.privacy.gateway import PrivacyGateway
from hisaab.privacy.vault import Vault

DATA = Path("data")
pytestmark = pytest.mark.skipif(
    not (DATA / "ground_truth" / "facts.json").exists(), reason="run scripts/generate_synthetic_data.py first"
)

QUESTION = "How much did I send to Rahul Kumar? My PAN is BQKPM7316M and phone +91 98450 12345"
PLANTED_IN_QUESTION = ["RAHUL KUMAR", "BQKPM7316M", "+91 98450 12345"]


class RecordingModel(FakeMessagesListChatModel):
    """Scripted replies; records the full payload of every call, tool schemas included."""

    sent: list[str] = []
    schemas: str = ""

    def bind_tools(self, tools, **kwargs):
        self.schemas = json.dumps([convert_to_openai_tool(t) for t in tools])
        return self

    def _generate(self, messages, *args, **kwargs):
        # dump whole messages: don't rely on llm.outbound_payload, which is code under test
        self.sent.append(json.dumps([m.model_dump() for m in messages], default=str, ensure_ascii=False))
        return super()._generate(messages, *args, **kwargs)


@pytest.fixture
def env(tmp_path, monkeypatch):  # monkeypatch undoes its replacements after each test
    conn = connect(tmp_path / "h.db")
    init_db(conn)
    vault = Vault(tmp_path / "vault.db", b"test-key-0123456789abcdef")
    ingest_folder(conn, vault, DATA / "statements", RuleCategorizer(conn, fallback=OracleCategorizer()))
    facts = json.loads((DATA / "ground_truth" / "facts.json").read_text(encoding="utf-8"))
    local = RecordingModel(responses=[AIMessage(content="answered locally")], sent=[])

    def run(*cloud_replies):
        cloud = RecordingModel(responses=list(cloud_replies) or [AIMessage(content="unused")], sent=[])
        monkeypatch.setattr(llm, "cloud_model", lambda _: cloud)
        monkeypatch.setattr(llm, "local_model", lambda _: local)
        gateway = PrivacyGateway(vault)
        # no canaries in the app's guard: real data has none, so don't let them help
        settings = Settings(vault_key="unused", privacy_mode="hybrid")
        app = build_graph(conn, gateway, EgressGuard(vault), settings)
        return app, cloud, local, gateway

    return run, conn, facts["canaries"]


def _call(name, args, call_id="call-1"):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def _cfg(thread="t"):
    return {"configurable": {"thread_id": thread}, "recursion_limit": 12}


def _assert_no_canary(payloads, canaries):
    blob = "\n".join(payloads).lower()
    assert [c for c in canaries if c.lower() in blob] == []


def test_no_canary_reaches_the_cloud_and_the_answer_is_rehydrated(env):
    run, _, canaries = env
    _, _, _, probe_gateway = run()
    token = probe_gateway.mask_text("RAHUL KUMAR").text  # stable token for this vault
    app, cloud, local, _ = run(
        _call("spend_summary", {"counterparty": token, "group_by": "month"}),
        # transaction rows put counterparties and tool output on the model's input
        _call("find_transactions", {"limit": 100}, "call-2"),
        AIMessage(content=f"You sent {token} ₹34,000."),
    )

    state = app.invoke({"messages": [HumanMessage(QUESTION)]}, _cfg())

    assert state["route"] == ["cloud", "cloud", "cloud"]
    assert len(cloud.sent) == 3 and local.sent == []
    assert token in cloud.sent[0]  # the model got the token in place of the name
    assert [m.status for m in state["messages"] if m.type == "tool"] == ["success", "success"]
    _assert_no_canary([*cloud.sent, cloud.schemas], canaries)
    assert "RAHUL KUMAR" in state["answer"]  # round trip works
    # state (and so the checkpoint) stays masked; only `answer` is rehydrated
    stored = " ".join(str(m.content) for m in state["messages"]).upper()
    assert not any(p in stored for p in PLANTED_IN_QUESTION)


def test_if_masking_fails_the_guard_reroutes_to_the_local_model(env, monkeypatch):
    run, _, canaries = env
    app, cloud, local, _ = run(AIMessage(content="should never be asked"))
    monkeypatch.setattr(
        PrivacyGateway, "mask_text", lambda self, text: type("R", (), {"text": text, "counts": {}})()
    )

    state = app.invoke({"messages": [HumanMessage(QUESTION)]}, _cfg())

    assert state["route"] == ["local_fallback"]
    assert cloud.sent == []  # failed CLOSED
    assert len(local.sent) == 1


@pytest.mark.parametrize("approved", [True, False])
def test_budget_rule_waits_for_approval(env, approved):
    run, conn, canaries = env
    args = {"category": "Food", "subcategory": "Dining & Delivery", "monthly_cap_inr": 15000}
    app, cloud, _, _ = run(_call("create_budget_rule", args), AIMessage(content="Done."))
    count = "SELECT COUNT(*) FROM budget_rules"

    paused = app.invoke({"messages": [HumanMessage("Cap dining at 15000")]}, _cfg())
    assert paused["__interrupt__"][0].value["action"] == "create_budget_rule"
    assert conn.execute(count).fetchone()[0] == 0

    done = app.invoke(Command(resume={"approved": approved, "by": "test"}), _cfg())
    assert done["answer"] == "Done."
    assert conn.execute(count).fetchone()[0] == int(approved)
    [result] = [m.content for m in done["messages"] if m.type == "tool"]
    assert json.loads(result)["status"] == ("saved" if approved else "rejected_by_user")
    _assert_no_canary([*cloud.sent, cloud.schemas], canaries)
