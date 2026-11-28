"""THE test for the blog post: no canary value ever reaches the cloud model.

Runs the real graph with a FAKE cloud model that records everything it's sent.
No API key or Ollama needed, so it runs in CI. Enable once agent/graph.py exists (phase 3).

Shape:
    class RecordingModel(FakeMessagesListChatModel): stores every input it receives
    monkeypatch agent.llm.cloud_model -> RecordingModel scripted to:
        1st call: AIMessage(tool_calls=[spend_summary(counterparty=<token from masked question>)])
        2nd call: AIMessage("You sent PERSON_xxx ₹N")
    app.invoke({"messages": [HumanMessage("How much did I send to Rahul Kumar? PAN BQKPM7316M")]})
    assert no canary from facts.json appears in any recorded input
    assert the final rehydrated answer DOES contain "RAHUL KUMAR"  (round trip works)
"""

import pytest

pytest.skip("enable in phase 3 once agent/graph.py is implemented", allow_module_level=True)
