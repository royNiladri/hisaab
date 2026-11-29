from eval.scoring import numbers_in, score


def test_indian_and_western_number_formats():
    assert 123456.0 in numbers_in("You spent ₹1,23,456 in total")
    assert 98718.0 in numbers_in("Groceries: INR 98,718.00")
    assert 23.0 in numbers_in("You save 23 months")


def test_score_number_keyword_interrupt():
    assert score({"expected_number": 7339.0, "tolerance": 1}, "Dining was ₹7,339.00")["pass"]
    assert not score({"expected_number": 7339.0, "tolerance": 1}, "Dining was ₹7,500")["pass"]
    assert score({"expected_text": ["8.65", "floating"]}, "It's 8.65% p.a., floating.")["pass"]
    assert score({"expected_interrupt": "create_budget_rule"}, "", "create_budget_rule")["pass"]


def test_equivalent_phrases_any_one_per_group():
    case = {"expected_text": ["8.65", ["not covered", "does not cover", "isn't covered"]]}
    assert score(case, "At 8.65: the policy does not cover it.")["pass"]
    assert score(case, "8.65. It isn\u2019t covered.")["pass"]
    assert not score(case, "8.65. Yes, it is covered.")["pass"]
    assert not score(case, "The policy does not cover it.")["pass"]  # the other group still applies
