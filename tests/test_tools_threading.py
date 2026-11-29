"""ToolNode runs tools on worker threads; the shared SQLite connections must cope."""

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from hisaab.agent.tools import make_tools
from hisaab.db.store import connect, init_db
from hisaab.privacy.gateway import PrivacyGateway
from hisaab.privacy.vault import Vault


def test_parallel_tool_calls_share_the_databases(tmp_path):
    conn = connect(tmp_path / "ledger.db")
    init_db(conn)
    vault = Vault(tmp_path / "vault.db", b"test-key-0123456789abcdef0123456789")
    g = StateGraph(MessagesState)
    g.add_node("tools", ToolNode(make_tools(conn, PrivacyGateway(vault))))
    g.add_edge(START, "tools")
    g.add_edge("tools", END)
    names = ["spend_summary", "find_transactions"] * 4
    calls = [{"name": n, "args": {}, "id": str(i)} for i, n in enumerate(names)]

    out = g.compile().invoke({"messages": [AIMessage(content="", tool_calls=calls)]})

    results = out["messages"][1:]
    assert len(results) == len(calls)
    # ToolNode turns tool exceptions into error messages, so check the status
    assert [m.status for m in results] == ["success"] * len(calls), results[0].content
