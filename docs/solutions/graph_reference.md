# Reference: agent node + graph wiring

Spend 20 minutes on it yourself first. Writing the wiring is how the loop sticks,
and it's what an interviewer will ask you to whiteboard.

> This code was written without LangGraph installed, so it wasn't run. If an
> import has moved in your installed version, check the LangGraph reference docs.
> The structure won't change.

```python
# add to the imports at the top of agent/graph.py
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from hisaab.agent.llm import invoke_guarded
from hisaab.agent.tools import make_tools


def make_agent_node(tools, settings, guard):
    def agent(state: AgentState) -> dict:
        messages = [system_message()] + state["messages"]
        response, route = invoke_guarded(messages, tools, settings, guard)
        return {"messages": [response], "route": [route]}

    return agent


def route_after_agent(state: AgentState) -> str:
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "finalize"


def build_graph(conn, gateway, guard, settings, retriever=None, checkpointer=None):
    tools = make_tools(conn, gateway, retriever)
    mask_input, mask_tool_output, finalize = make_privacy_nodes(gateway)

    g = StateGraph(AgentState)
    g.add_node("mask_input", mask_input)
    g.add_node("agent", make_agent_node(tools, settings, guard))
    g.add_node("tools", ToolNode(tools))
    g.add_node("mask_tool_output", mask_tool_output)
    g.add_node("finalize", finalize)

    g.add_edge(START, "mask_input")
    g.add_edge("mask_input", "agent")
    g.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "finalize": "finalize"})
    g.add_edge("tools", "mask_tool_output")
    g.add_edge("mask_tool_output", "agent")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
```

## Answers to the questions in the docstrings

**Why prepend the system prompt on every call instead of storing it in state?**
The checkpoint stays small and holds only the conversation. You can change the
prompt without migrating saved threads, and the prompt version becomes a
deploy-time setting rather than data.

**Why does `interrupt()` need a checkpointer?**
An interrupt suspends the graph in the middle of a run and returns to the caller.
To resume later, possibly from another process or after a human takes an hour to
answer, LangGraph needs the full state saved under a `thread_id`.
`Command(resume=...)` reloads that state and re-enters the node that interrupted.
Note: the interrupted node **re-executes from its start** on resume. Put side
effects *after* the `interrupt()` call (as `create_budget_rule` does), never before it.

**Why a hand-written router instead of `tools_condition`?**
It's the same 3 lines, and you'll extend it. For example, you might route to a
`budget_guard` node, or stop after N tool calls to prevent runaway loops (see the
`recursion_limit` config).

## Running it with human approval (CLI sketch)

```python
from langgraph.types import Command

cfg = {"configurable": {"thread_id": "cli-1"}, "recursion_limit": 12}
state = app.invoke({"messages": [HumanMessage(question)]}, cfg)
while "__interrupt__" in state:
    payload = state["__interrupt__"][0].value
    ok = typer.confirm(f"Approve {payload}?")
    state = app.invoke(Command(resume={"approved": ok, "by": "cli"}), cfg)
print(state["answer"])
```
