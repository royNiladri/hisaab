"""Traces are an egress path too: raw inputs must not reach the trace store.

Uses real MLflow autolog against a throwaway SQLite store, with a fake chain (no Ollama).
"""

import mlflow
import pytest
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from hisaab.observability import REDACTION_FAILED, make_span_redactor

CANARY = "ZZCANARY PERSONNAME"


@pytest.fixture
def tracing(tmp_path):  # fixture: code before `yield` is setup, after it is teardown
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'traces.db').as_posix()}")
    exp_id = mlflow.create_experiment("redaction", artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment(experiment_id=exp_id)
    mlflow.langchain.autolog()

    def run(keep_outputs: bool = False, work=None):
        mlflow.tracing.configure(span_processors=[make_span_redactor(keep_outputs)])
        chain = RunnableLambda(lambda text: text.lower()) | RunnableLambda(lambda text: "Food/Groceries")
        (work or (lambda: chain.invoke(f"UPI/DR/1/{CANARY}/Salary")))()
        mlflow.flush_trace_async_logging()
        [trace] = mlflow.search_traces(locations=[exp_id], return_type="list")
        return trace

    yield run
    mlflow.langchain.autolog(disable=True)
    mlflow.tracing.reset()
    mlflow.set_tracking_uri(previous)


def test_default_withholds_inputs_and_outputs(tracing):
    exported = tracing().to_json()
    assert "zzcanary" not in exported.lower()
    assert "Food/Groceries" not in exported


def test_keep_outputs_still_withholds_inputs(tracing):
    # the middle step OUTPUTS its (lowercased) input, so only check the raw input form
    exported = tracing(keep_outputs=True).to_json()
    assert CANARY not in exported
    assert "Food/Groceries" in exported


def test_streamed_tokens_are_not_kept_as_events(tracing):
    # a real chat model emits one event per token: the output, in pieces
    model = GenericFakeChatModel(messages=iter([AIMessage(content="secretword another")]))
    trace = tracing(work=lambda: list(model.stream("hello")))
    assert [e for sp in trace.data.spans for e in sp.events] == []
    assert "secretword" not in trace.to_json()


def test_error_messages_do_not_reach_the_trace(tracing):
    def explode(_):
        raise ValueError(f"cannot parse {CANARY}")

    def work():
        with pytest.raises(ValueError):
            RunnableLambda(explode).invoke("x")

    trace = tracing(work=work)
    assert CANARY not in trace.to_json() + str(trace.info.response_preview)
    assert trace.data.spans[0].status.status_code == "ERROR"  # still visible as a failure


def test_redactor_fails_closed():
    class Unprintable:
        def __str__(self):
            raise RuntimeError("boom")

    class FakeSpan:
        inputs, outputs = Unprintable(), None

        def set_inputs(self, v):
            self.inputs = v

        def set_outputs(self, v):
            self.outputs = v

    span = FakeSpan()
    make_span_redactor()(span)
    assert span.inputs == REDACTION_FAILED
