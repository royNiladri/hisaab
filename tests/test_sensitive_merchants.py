import pytest

from hisaab.ingest.pipeline import SENSITIVE_MERCHANT_RX


@pytest.mark.parametrize(
    "name", ["DR ANITA RAO CLINIC", "SUNRISE DIAGNOSTICS", "APOLLO PHARMACY", "SURAKSHA HEALTH INSURANCE"]
)
def test_health_merchant_names_are_caught_without_the_categorizer(name):
    assert SENSITIVE_MERCHANT_RX.search(name)


@pytest.mark.parametrize("name", ["SWIGGY", "BESCOM", "ZEPTO"])
def test_ordinary_merchants_pass(name):
    assert not SENSITIVE_MERCHANT_RX.search(name)
