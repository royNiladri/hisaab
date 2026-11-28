"""MLflow tracing setup. One call at process start.

What you get in the MLflow UI (http://localhost:5000 -> Experiments -> hisaab -> Traces):
  * one trace per `ask`, with a span per graph node, LLM call and tool call
  * token usage + latency per LLM span
  * our custom attributes: privacy.route (cloud | local | local_fallback), privacy.findings
  * tags you set per run (privacy_mode, model names, git sha) for slicing traces

Traces are another place data can leak. We only ever put MASKED data in graph
state and tool outputs, so traces hold the masked view by construction. If you ever
point tracking at a hosted MLflow, that property is what makes it acceptable.
"""

from __future__ import annotations

import subprocess

from hisaab.config import Settings


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def setup_tracing(s: Settings) -> None:
    import mlflow

    mlflow.set_tracking_uri(s.mlflow_tracking_uri)
    mlflow.set_experiment(s.mlflow_experiment)
    mlflow.langchain.autolog()  # traces LangGraph nodes, LLM calls, tool calls


def run_tags(s: Settings) -> dict[str, str]:
    return {
        "privacy_mode": s.privacy_mode,
        "cloud_model": s.cloud_model,
        "local_model": s.local_model,
        "git_sha": git_sha(),
    }
