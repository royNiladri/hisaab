"""MLflow tracing setup. One call at process start.

What you get in the MLflow UI (http://localhost:5000 -> Experiments -> hisaab -> Traces):
  * a span per chain step and LLM call, with token usage and latency
  * our custom attributes: privacy.route (cloud | local | local_fallback), privacy.findings
  * (phase 3) one trace per `ask`, with a span per graph node and tool call

Traces are another place data can leak. Autolog records the INPUTS and OUTPUTS of every
span, whatever they hold: the categorizer's inputs are raw narrations. So every span goes
through a redaction processor before export, and the default is to withhold everything.
Each caller opts in to what it knows is safe.

MLflow catches an exception from a span processor, logs a warning and exports the span
UNCHANGED (fail open). The processor therefore handles its own errors and fails closed.

Inputs and outputs are not the only copies. Chat models add a `new_token` event per
streamed token (the output, in fragments, which a substring scan will not find), and errors
add exception events plus a status description. Events are always dropped and error
descriptions cleared. There is no public API to remove events, so this uses a private
field; tests/test_trace_redaction.py fails if an MLflow upgrade breaks it.

Phase 3 must not reuse keep_outputs=True blindly: the graph's final output holds the
rehydrated answer.
"""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Callable
from typing import Any

from hisaab.config import Settings

REDACTION_FAILED = "[withheld: redaction failed]"
_log = logging.getLogger(__name__)


def _withheld(value: Any) -> dict[str, Any]:
    return {"withheld": True, "chars": len(str(value))}  # size is useful, content is not


def make_span_redactor(keep_outputs: bool = False) -> Callable[[Any], None]:
    def redact_span(span: Any) -> None:  # MLflow requires exactly one argument
        _drop_events_and_error_text(span)
        parts = [("inputs", span.set_inputs)]
        if not keep_outputs:
            parts.append(("outputs", span.set_outputs))
        for name, write in parts:
            try:
                value = getattr(span, name)
                if value is not None:
                    write(_withheld(value))
            except Exception:  # broad on purpose: anything escaping here exports raw data
                write(REDACTION_FAILED)

    return redact_span


def _drop_events_and_error_text(span: Any) -> None:
    try:
        span._span._events = []  # private: the OpenTelemetry span under MLflow's LiveSpan
        if span.status.status_code == "ERROR":
            span.set_status("ERROR")  # keeps the failure visible, drops the message
    except Exception:  # never let this stop input/output redaction below
        _log.warning("Could not strip span events; check the MLflow version", exc_info=False)


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def setup_tracing(s: Settings, keep_outputs: bool = False) -> None:
    import mlflow

    mlflow.set_tracking_uri(s.mlflow_tracking_uri)
    mlflow.set_experiment(s.mlflow_experiment)
    # register the redactor BEFORE autolog, so no span can be created without it
    mlflow.tracing.configure(span_processors=[make_span_redactor(keep_outputs)])
    mlflow.langchain.autolog()  # traces LangGraph nodes, LLM calls, tool calls


def run_tags(s: Settings) -> dict[str, str]:
    return {
        "privacy_mode": s.privacy_mode,
        "cloud_model": s.cloud_model,
        "local_model": s.local_model,
        "git_sha": git_sha(),
    }
