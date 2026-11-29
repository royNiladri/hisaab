"""The eval runner's leak gate must be able to fail. A gate that can't is decoration."""

from langchain_core.language_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.messages import HumanMessage as Human

import hisaab.agent.llm as llm
from eval.run_eval import RecordingGuard, cloud_cost, copy_db, evaluate_mode, gate, load_cases, summarize
from hisaab.config import Settings
from hisaab.db.store import connect, init_db
from hisaab.privacy.vault import Vault

KEY = "test-key-0123456789abcdef"
BUDGET = {"category": "Food", "subcategory": "Dining & Delivery", "monthly_cap_inr": 15000}


class Scripted(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


def _setup(tmp_path, monkeypatch, *replies):
    conn = connect(tmp_path / "h.db")
    init_db(conn)
    conn.close()
    Vault(tmp_path / "v.db", KEY.encode())._db.close()
    model = Scripted(responses=list(replies))
    monkeypatch.setattr(llm, "cloud_model", lambda _: model)
    monkeypatch.setattr(llm, "local_model", lambda _: model)
    return Settings(
        vault_key=KEY, db_path=tmp_path / "h.db", vault_path=tmp_path / "v.db", privacy_mode="hybrid"
    )


def _case(question, **expect):
    return {"id": "c1", "type": "sql", "question": question, **expect}


def test_gate_fails_when_a_planted_value_gets_past_the_runtime_layers(tmp_path, monkeypatch):
    # a name nobody has seen: no pattern or vault entry catches it, only the canary scan can
    settings = _setup(tmp_path, monkeypatch, AIMessage(content="ok"))
    cases = [_case("What did Zubin Contractor pay?", expected_text=["ok"])]

    _, metrics = evaluate_mode(settings, cases, ["ZUBIN CONTRACTOR"], None)

    assert metrics["leaks"] == 1 and metrics["cloud_payloads_checked"] == 1
    assert gate("hybrid", metrics)


def test_blocked_payload_is_not_counted_as_sent(tmp_path):
    guard = RecordingGuard(Vault(tmp_path / "v.db", KEY.encode()))
    try:
        guard.assert_clean("PAN BQKPM7316M")
    except Exception:
        pass
    guard.assert_clean("nothing sensitive")
    assert guard.cleared == ["nothing sensitive"]


def test_a_run_that_checked_nothing_does_not_pass(tmp_path, monkeypatch):
    settings = _setup(tmp_path, monkeypatch, AIMessage(content="ok"))
    cases = [_case("My PAN is BQKPM7316M", expected_text=["ok"])]
    monkeypatch.setattr(
        "hisaab.privacy.gateway.PrivacyGateway.mask_text",
        lambda self, text: type("R", (), {"text": text, "counts": {}})(),
    )

    results, metrics = evaluate_mode(settings, cases, ["BQKPM7316M"], None)

    assert results[0]["routes"] == ["local_fallback"]
    assert metrics["leaks"] == 0 and gate("hybrid", metrics)


def test_budget_case_is_approved_on_a_copy_and_the_real_database_is_untouched(tmp_path, monkeypatch):
    call = AIMessage(content="", tool_calls=[{"name": "create_budget_rule", "args": BUDGET, "id": "1"}])
    settings = _setup(tmp_path, monkeypatch, call, AIMessage(content="Saved."))
    case = {"id": "h", "type": "hitl", "question": "Cap dining", "expected_interrupt": "create_budget_rule"}

    results, metrics = evaluate_mode(settings, [case], ["UNUSED CANARY"], None)

    assert results[0]["pass"] and metrics["accuracy"] == 1 and gate("hybrid", metrics) == []
    real = connect(settings.db_path)
    assert real.execute("SELECT COUNT(*) FROM budget_rules").fetchone()[0] == 0


def test_a_crashing_case_is_recorded_and_the_rest_still_run(tmp_path, monkeypatch):
    settings = _setup(tmp_path, monkeypatch, AIMessage(content="ok"))
    real_invoke = llm.invoke_guarded

    def flaky(messages, *args):
        if any(isinstance(m, Human) and "boom" in m.content for m in messages):
            raise ConnectionError("model is down")
        return real_invoke(messages, *args)

    monkeypatch.setattr("hisaab.agent.graph.invoke_guarded", flaky)
    cases = [_case("boom", expected_text=["ok"]), _case("fine", expected_text=["ok"]) | {"id": "c2"}]

    results, metrics = evaluate_mode(settings, cases, ["UNUSED CANARY"], None)

    assert [r["pass"] for r in results] == [False, True]
    assert metrics["errors"] == 1 and metrics["accuracy"] == 0.5


def test_local_only_must_not_clear_anything_for_the_cloud():
    record = {"type": "sql", "pass": True, "error": "", "routes": [], "secs": 1.0}
    record |= {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    assert gate("local_only", summarize([record], [], ["X"])) == []
    assert gate("local_only", summarize([record], ["sent"], ["X"]))


def test_copy_db_does_not_create_a_missing_source(tmp_path):
    try:
        copy_db(tmp_path / "missing.db", tmp_path / "copy.db")
    except Exception:
        pass
    assert not (tmp_path / "missing.db").exists()


def test_only_cloud_calls_are_costed():
    usage = [{"input_tokens": 100_000, "output_tokens": 10_000}, {"input_tokens": 5000, "output_tokens": 9}]
    cost = cloud_cost("claude-haiku-5-5", usage, ["cloud", "local_fallback"])
    assert round(cost, 6) == 0.015
    assert cloud_cost("claude-haiku-5-5", usage, ["local", "local"]) == 0.0


def test_unknown_cost_is_not_reported_as_free():
    usage = [{"input_tokens": 10, "output_tokens": 1}]
    assert cloud_cost("some-other-model", usage, ["cloud"]) is None
    assert cloud_cost("claude-haiku-5-5", [{}], ["cloud"]) is None  # no usage reported
    assert cloud_cost("claude-haiku-5-5", [{"input_tokens": 100_001}], ["cloud"]) is None
    record = {"type": "sql", "pass": True, "error": "", "routes": ["cloud"], "secs": 1.0}
    record |= {"input_tokens": 10, "output_tokens": 1, "cost_usd": None}
    assert "est_cloud_cost_usd" not in summarize([record], ["x"], ["Y"])


def test_golden_set_loads():
    assert len(load_cases()) == 12
