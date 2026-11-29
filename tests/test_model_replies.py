"""Shapes real models return that a plain-string fake never would (found in live runs)."""

from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama

from hisaab.agent.graph import NO_ANSWER, make_privacy_nodes
from hisaab.agent.llm import _for_local


class _NoopGateway:
    def rehydrate(self, text):
        return text


CALL = {"name": "spend_summary", "args": {}, "id": "a", "type": "tool_call"}
CLAUDE_BLOCKS = [
    {"type": "thinking", "thinking": "private chain of thought", "signature": "c2ln"},
    {"type": "text", "text": "You spent ₹100."},
]


def _finalize(content):
    finalize = make_privacy_nodes(_NoopGateway())[2]
    return finalize({"messages": [AIMessage(content=content)]})["answer"]


def test_answer_keeps_only_text_blocks():
    assert _finalize(CLAUDE_BLOCKS) == "You spent ₹100."


def test_empty_reply_gets_an_explicit_message():
    assert _finalize("") == NO_ANSWER


def test_claude_history_is_accepted_by_the_local_model_adapter():
    history = [
        HumanMessage("q"),
        AIMessage(
            content=[*CLAUDE_BLOCKS, {"type": "tool_use", "id": "a", "name": "x", "input": {}}],
            tool_calls=[CALL],
        ),
    ]
    converted = _for_local(history)
    assert converted[1].content == "You spent ₹100."
    assert converted[1].tool_calls == history[1].tool_calls
    # the real adapter's conversion step, which raised ValueError; makes no network call
    ChatOllama(model="unused")._convert_messages_to_ollama_messages(converted)
