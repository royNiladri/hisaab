"""Deterministic loan math. The LLM decides WHAT to compute; Python computes it.

LLMs are bad at multi-step arithmetic and worse at amortization. Anything with
a closed form or a simulation belongs in a tool, never in the model's head.

Formulas
  EMI  = P·r·(1+r)^n / ((1+r)^n − 1),   r = annual% / 1200
  n    = −log(1 − r·P/EMI) / log(1+r)    (months to repay P at a given EMI)
We simulate month-by-month (rounding interest to paise each month) because that
matches how lenders actually post interest, so totals agree with statements.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass


def emi(principal: float, annual_rate_pct: float, months: int) -> float:
    r = annual_rate_pct / 1200
    return round(principal * r * (1 + r) ** months / ((1 + r) ** months - 1), 0)


def months_to_repay(principal: float, annual_rate_pct: float, emi_amt: float) -> float:
    r = annual_rate_pct / 1200
    return -math.log(1 - r * principal / emi_amt) / math.log(1 + r)


def simulate(
    balance: float, annual_rate_pct: float, emi_amt: float, max_months: int = 1000
) -> tuple[int, float]:
    r = annual_rate_pct / 1200
    months, total_interest = 0, 0.0
    while balance > 0.005 and months < max_months:
        interest = round(balance * r, 2)
        if emi_amt <= interest:
            raise ValueError("EMI does not cover monthly interest; loan never amortizes")
        balance = round(balance - min(emi_amt - interest, balance), 2)
        total_interest += interest
        months += 1
    return months, round(total_interest, 2)


def outstanding_estimate(
    principal: float, annual_rate_pct: float, emi_amt: float, first_emi_month: str, as_of_month: str
) -> dict:
    """Balance after the EMI of `as_of_month` ('YYYY-MM'), from the original loan terms."""
    (y0, m0), (y1, m1) = (map(int, v.strip().split("-")[:2]) for v in (first_emi_month, as_of_month))
    paid = (y1 - y0) * 12 + (m1 - m0) + 1  # both months inclusive
    if paid < 1:
        raise ValueError("as_of_month is before the first EMI")
    r = annual_rate_pct / 1200
    balance = principal
    for _ in range(paid):
        interest = round(balance * r, 2)
        balance = round(balance - min(emi_amt - interest, balance), 2)
    return {
        "outstanding_inr": balance,
        "emis_paid": paid,
        "assumptions": "ESTIMATE. Assumes full disbursal before the first EMI, an unchanged rate and no "
        "earlier prepayments. The lender's statement is authoritative.",
    }


@dataclass
class PrepaymentImpact:
    mode: str
    outstanding_before: float
    prepayment: float
    emi_before: float
    emi_after: float
    months_remaining_before: int
    months_remaining_after: int
    months_saved: int
    interest_remaining_before: float
    interest_remaining_after: float
    interest_saved: float

    def as_dict(self) -> dict:
        return asdict(self)


def prepayment_impact(
    outstanding: float,
    annual_rate_pct: float,
    current_emi: float,
    prepayment: float,
    mode: str = "reduce_tenure",
) -> PrepaymentImpact:
    """mode: 'reduce_tenure' (EMI unchanged, the usual lender default) or 'reduce_emi'."""
    if prepayment <= 0 or prepayment >= outstanding:
        raise ValueError("prepayment must be > 0 and < outstanding")
    m0, i0 = simulate(outstanding, annual_rate_pct, current_emi)
    new_bal = outstanding - prepayment
    if mode == "reduce_tenure":
        new_emi = current_emi
    elif mode == "reduce_emi":
        new_emi = emi(new_bal, annual_rate_pct, m0)
    else:
        raise ValueError("mode must be 'reduce_tenure' or 'reduce_emi'")
    m1, i1 = simulate(new_bal, annual_rate_pct, new_emi)
    return PrepaymentImpact(
        mode, outstanding, prepayment, current_emi, new_emi, m0, m1, m0 - m1, i0, i1, round(i0 - i1, 2)
    )
