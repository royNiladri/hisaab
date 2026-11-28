"""LangChain tool wrappers around the plain functions in hisaab.tools.*

The docstrings and type hints ARE the tool schema the model sees. Treat them like an
API contract: precise names, enums for closed sets, examples of formats. Most
"the agent picked the wrong tool" bugs are really tool-description bugs.
(Anthropic's "Writing effective tools for agents" is the reference here.)

Every wrapper masks its own return value (defense in depth, layer 2). So even the
MLflow span for the tool call records the masked view, and the raw value never
enters graph state or traces.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Literal

from langchain_core.tools import tool
from langgraph.types import interrupt

from hisaab.privacy.gateway import PrivacyGateway
from hisaab.tools import finance
from hisaab.tools.loan_calc import prepayment_impact


def make_tools(conn: sqlite3.Connection, gateway: PrivacyGateway, retriever=None) -> list:
    def safe(result: dict) -> str:
        masked, _ = gateway.mask_obj(result)
        return json.dumps(masked, ensure_ascii=False)

    @tool
    def spend_summary(
        group_by: Literal["category", "subcategory", "month", "counterparty"] = "category",
        start_month: str | None = None,
        end_month: str | None = None,
        category: str | None = None,
        subcategory: str | None = None,
        counterparty: str | None = None,
        direction: Literal["DR", "CR"] = "DR",
    ) -> str:
        """Total money out (DR) or in (CR), grouped by one dimension.
        Months are 'YYYY-MM', inclusive. counterparty is a pseudonym token like PERSON_3fa91c
        or a merchant name. Use list_categories for valid category/subcategory names."""
        return safe(
            finance.spend_summary(
                conn, group_by, start_month, end_month, category, subcategory, counterparty, direction
            )
        )

    @tool
    def find_transactions(
        start_month: str | None = None,
        end_month: str | None = None,
        category: str | None = None,
        subcategory: str | None = None,
        counterparty: str | None = None,
        direction: Literal["DR", "CR"] = "DR",
        min_amount_inr: float | None = None,
        limit: int = 25,
    ) -> str:
        """List individual transactions (newest first) matching filters. Max 100 rows."""
        return safe(
            finance.find_transactions(
                conn,
                start_month,
                end_month,
                category,
                subcategory,
                counterparty,
                direction,
                min_amount_inr,
                limit,
            )
        )

    @tool
    def list_categories() -> str:
        """The category -> subcategory taxonomy used for all transactions."""
        return json.dumps(finance.list_categories())

    @tool
    def loan_prepayment(
        outstanding_inr: float,
        annual_rate_pct: float,
        current_emi_inr: float,
        prepayment_inr: float,
        mode: Literal["reduce_tenure", "reduce_emi"] = "reduce_tenure",
    ) -> str:
        """Exact effect of a part-prepayment on a reducing-balance loan: months saved,
        interest saved, new EMI. Always use this instead of estimating."""
        return json.dumps(
            prepayment_impact(
                outstanding_inr, annual_rate_pct, current_emi_inr, prepayment_inr, mode
            ).as_dict()
        )

    @tool
    def search_documents(query: str, k: int = 4) -> str:
        """Search the household's own documents (home loan sanction letter, health insurance
        policy, rent agreement). Returns passages with document and section for citation."""
        if retriever is None:
            return json.dumps({"error": "document index not built; run `hisaab index-docs`"})
        return safe({"passages": retriever.search(query, k=k)})

    @tool
    def create_budget_rule(category: str, subcategory: str, monthly_cap_inr: float) -> str:
        """Create a monthly spending cap. Requires human approval before it is saved."""
        # interrupt() pauses the graph and persists state via the checkpointer.
        # The CLI/UI shows this payload, then resumes with Command(resume={...}).
        decision = interrupt(
            {
                "action": "create_budget_rule",
                "category": category,
                "subcategory": subcategory,
                "monthly_cap_inr": monthly_cap_inr,
            }
        )
        if not decision or not decision.get("approved"):
            return json.dumps({"status": "rejected_by_user"})
        return json.dumps(
            finance.create_budget_rule(
                conn, category, subcategory, monthly_cap_inr, approved_by=decision.get("by", "user")
            )
        )

    return [
        spend_summary,
        find_transactions,
        list_categories,
        loan_prepayment,
        search_documents,
        create_budget_rule,
    ]
