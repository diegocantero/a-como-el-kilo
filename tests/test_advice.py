from preciocentral.application.advice import Advice, advise


def test_rise_of_5pct_or_more_suggests_buying_early():
    a = advise(latest=1000, p10=1000, p50=1100, p90=1200)
    assert a.action == "buy"
    assert a.change_pct == 10.0


def test_drop_of_5pct_or_more_suggests_waiting():
    a = advise(latest=1000, p10=850, p50=900, p90=950)
    assert a.action == "wait"


def test_small_change_is_steady():
    a = advise(latest=1000, p10=950, p50=1030, p90=1100)
    assert a.action == "steady"


def test_wide_range_is_flagged_uncertain():
    assert advise(latest=1000, p10=700, p50=1000, p90=1300).uncertain
    assert not advise(latest=1000, p10=900, p50=1000, p90=1100).uncertain


def test_advice_has_buyer_and_seller_lines():
    a = advise(latest=1000, p10=1000, p50=1100, p90=1200)
    assert isinstance(a, Advice)
    assert a.label and a.buyer and a.seller and a.summary
