"""The agent: a hand-written ReAct loop in LangGraph, with the privacy boundary as graph nodes.

    START
      │
      ▼
  mask_input ──► agent ──(tool_calls?)──yes──► tools ──► mask_tool_output ──┐
                   ▲                                                         │
                   └─────────────────────────────────────────────────────────┘
                   │ no
                   ▼
               finalize (rehydrate locally) ──► END

ReAct = Reason + Act (Yao et al., 2022): the model alternates between thinking,
calling a tool, and reading the observation, until it can answer. In LangGraph
that loop is just a cycle in a graph: agent -> tools -> agent, exited by a
conditional edge when the model stops asking for tools.

YOUR JOB (phase 3, ~40 lines): implement `agent_node` and `build_graph`.
The privacy nodes are done; they're tested in tests/test_privacy.py.
Stuck for more than 20 minutes? Look at docs/solutions/graph_reference.md.
"""

from __future__ import annotations

import operator
from datetime import date
from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from hisaab.agent.llm import invoke_guarded
from hisaab.agent.prompts import SYSTEM_PROMPT
from hisaab.agent.tools import make_tools
from hisaab.privacy.gateway import PrivacyGateway


class AgentState(MessagesState):
    """messages (from MessagesState) always hold the MASKED conversation.
    The rehydrated answer goes in `answer`, never back into `messages`. Otherwise
    the next turn would send real names to the cloud."""

    answer: str | None
    route: Annotated[list[str], operator.add]  # cloud | local | local_fallback per agent step
    privacy_events: Annotated[list[dict], operator.add]


NO_ANSWER = "I couldn't produce an answer for that. Please try rephrasing the question."


def make_privacy_nodes(gateway: PrivacyGateway):
    def mask_input(state: AgentState) -> dict:
        """Mask the latest human message (layer 1: user text -> tokens)."""
        last = state["messages"][-1]
        if not isinstance(last, HumanMessage):
            return {}
        r = gateway.mask_text(last.content)
        # same id => add_messages REPLACES the message instead of appending
        return {
            "messages": [HumanMessage(content=r.text, id=last.id)],
            "privacy_events": [{"node": "mask_input", **r.counts}] if r.counts else [],
        }

    def mask_tool_output(state: AgentState) -> dict:
        """Re-mask every ToolMessage since the last AI turn (layer 2, defense in depth).
        Tools already mask their own output; this catches a tool that forgot."""
        replaced, events = [], []
        for m in reversed(state["messages"]):
            if not isinstance(m, ToolMessage):
                break
            r = gateway.mask_text(m.content if isinstance(m.content, str) else str(m.content))
            if r.counts:
                events.append({"node": "mask_tool_output", "tool": m.name, **r.counts})
                replaced.append(
                    ToolMessage(content=r.text, tool_call_id=m.tool_call_id, name=m.name, id=m.id)
                )
        return {"messages": replaced, "privacy_events": events}

    def finalize(state: AgentState) -> dict:
        """Rehydrate tokens -> real values. Local only, final answer only."""
        # .text keeps only text blocks: str(content) would dump thinking blocks on the user
        text = str(state["messages"][-1].text).strip()
        return {"answer": gateway.rehydrate(text) if text else NO_ANSWER}

    return mask_input, mask_tool_output, finalize


def system_message(coverage: str = "May 2026 to Oct 2026") -> SystemMessage:
    return SystemMessage(content=SYSTEM_PROMPT.format(today=date.today().isoformat(), coverage=coverage))


# --------------------------------------------------------------------------- #
# TODO(phase-3): you write these                                               #
# --------------------------------------------------------------------------- #


def make_agent_node(tools: list, settings, guard):
    """Return a node function `agent(state) -> dict`.

    Steps:
      1. messages = [system_message()] + state["messages"]
      2. response, route = invoke_guarded(messages, tools, settings, guard)   (agent/llm.py)
      3. return {"messages": [response], "route": [route]}
    Note: the system prompt is prepended per call, not stored in state. Why is that useful?
    (Hint: prompt versioning, and what goes into the checkpoint.)
    """

    def agent(state: AgentState) -> dict:
        messages = [system_message()] + state["messages"]
        response, route = invoke_guarded(messages, tools, settings, guard)
        return {"messages": [response], "route": [route]}

    return agent


def router(state: AgentState) -> str:
    """Return the next node name: "tools" or "finalize".

    If the last message is an AIMessage that contains a tool call, go to "tools".
    Otherwise go to "finalize". (The model can ask for tools multiple times.)
    """
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "finalize"


def build_graph(conn, gateway: PrivacyGateway, guard, settings, retriever=None, checkpointer=None):
    """Wire the graph. Steps:
    1. tools = make_tools(conn, gateway, retriever)                 (agent/tools.py)
    2. g = StateGraph(AgentState)
    3. add nodes: mask_input, agent, tools (langgraph.prebuilt.ToolNode(tools)),
       mask_tool_output, finalize
    4. edges: START->mask_input->agent; tools->mask_tool_output->agent; finalize->END
    5. conditional edge from agent: tool_calls on last AIMessage? -> "tools" else "finalize"
       (write the router yourself rather than importing tools_condition. It's 3 lines.)
    6. return g.compile(checkpointer=checkpointer or InMemorySaver())
       A checkpointer is REQUIRED for interrupt() (human approval) to work. Why?
    """
    tools = make_tools(conn, gateway, retriever)
    g = StateGraph(AgentState)

    mask_input, mask_tool_output, finalize = make_privacy_nodes(gateway)
    agent_node = make_agent_node(tools, settings, guard)

    g.add_node("mask_input", mask_input)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(tools))
    g.add_node("mask_tool_output", mask_tool_output)
    g.add_node("finalize", finalize)

    g.add_edge(START, "mask_input")
    g.add_edge("mask_input", "agent")
    g.add_edge("tools", "mask_tool_output")
    g.add_edge("mask_tool_output", "agent")
    g.add_edge("finalize", END)

    g.add_conditional_edges("agent", router, {"tools": "tools", "finalize": "finalize"})

    return g.compile(checkpointer=checkpointer or InMemorySaver())
