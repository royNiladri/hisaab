import json
from pathlib import Path

import pytest

from hisaab.tools.loan_calc import outstanding_estimate, prepayment_impact

FACTS = Path("data/ground_truth/facts.json")


@pytest.mark.skipif(not FACTS.exists(), reason="run scripts/generate_synthetic_data.py first")
def test_estimate_and_prepayment_chain_match_ground_truth():
    loan = json.loads(FACTS.read_text(encoding="utf-8"))["loan"]
    est = outstanding_estimate(4_500_000, 8.65, 39_480, "2025-04", "2026-10")
    assert est["emis_paid"] == loan["emis_paid_through_2026_10"]
    assert est["outstanding_inr"] == pytest.approx(loan["outstanding_after_2026_10_emi"], abs=1)
    impact = prepayment_impact(est["outstanding_inr"], 8.65, 39_480, 200_000)
    assert impact.months_saved == loan["months_saved_with_2L_prepay"]
    assert impact.interest_saved == pytest.approx(loan["interest_saved_with_2L_prepay"], abs=5)


def test_a_month_before_the_first_emi_is_rejected():
    with pytest.raises(ValueError):
        outstanding_estimate(4_500_000, 8.65, 39_480, "2025-04", "2025-03")
