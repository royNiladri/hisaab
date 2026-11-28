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

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import MessagesState

from hisaab.agent.prompts import SYSTEM_PROMPT
from hisaab.privacy.gateway import PrivacyGateway


class AgentState(MessagesState):
    """messages (from MessagesState) always hold the MASKED conversation.
    The rehydrated answer goes in `answer`, never back into `messages`. Otherwise
    the next turn would send real names to the cloud."""

    answer: str | None
    route: Annotated[list[str], operator.add]  # cloud | local | local_fallback per agent step
    privacy_events: Annotated[list[dict], operator.add]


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
        last = state["messages"][-1]
        text = last.content if isinstance(last.content, str) else str(last.content)
        return {"answer": gateway.rehydrate(text)}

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
    raise NotImplementedError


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
    raise NotImplementedError
