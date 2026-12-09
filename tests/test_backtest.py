import numpy as np
import pandas as pd
import pytest

from preciocentral.application.backtest import coverage, mae, mape, rolling_origins


def test_rolling_origins_never_overlap_train_and_test():
    dates = pd.date_range("2015-01-03", periods=300, freq="7D")
    origins = rolling_origins(dates, n_origins=10, step=4, max_horizon=4, min_train=104)
    assert len(origins) == 10
    assert origins == sorted(origins)
    # last origin leaves room for the max horizon
    assert origins[-1] <= dates[-1 - 4]
    # enough training history before the first origin
    assert (dates <= origins[0]).sum() >= 104
    assert all((b - a).days == 28 for a, b in zip(origins, origins[1:]))


def test_rolling_origins_too_short_raises():
    dates = pd.date_range("2020-01-04", periods=50, freq="7D")
    with pytest.raises(ValueError):
        rolling_origins(dates, n_origins=10, step=4, max_horizon=4, min_train=104)


def test_metrics():
    y = np.array([100.0, 200.0])
    p = np.array([110.0, 180.0])
    assert mae(y, p) == pytest.approx(15.0)
    assert mape(y, p) == pytest.approx(10.0)
    assert coverage(y, np.array([90, 210]), np.array([120, 220])) == pytest.approx(0.5)


def test_summarize_and_select_on_common_sample():
    from preciocentral.application.backtest import select_models, summarize

    rows = []
    for o in range(3):
        for model, err in (("naive", 10.0), ("lightgbm", 5.0)):
            rows.append(dict(model=model, product="A", origin=o, horizon=1, actual=100.0,
                             p10=90.0, p50=100.0 + err, p90=120.0))
    # lightgbm has one extra forecast that the naive model lacks: must be ignored
    rows.append(dict(model="lightgbm", product="A", origin=9, horizon=1, actual=100.0,
                     p10=0.0, p50=1000.0, p90=2000.0))
    bt = pd.DataFrame(rows)
    summ = summarize(bt)
    a = summ[(summ["model"] == "lightgbm") & (summ["product"] == "A")].iloc[0]
    assert a["mae"] == pytest.approx(5.0) and a["n"] == 3
    sel = select_models(summ)
    assert sel.loc["A", "model"] == "lightgbm"
    assert sel.loc["A", "baseline_mae"] == pytest.approx(10.0)


def test_split_origins_selection_before_test():
    from preciocentral.application.backtest import split_origins

    origins = list(pd.date_range("2024-01-06", periods=10, freq="28D"))
    sel, test = split_origins(origins, n_test=4)
    assert len(sel) == 6 and len(test) == 4
    assert max(sel) < min(test)


def test_heldout_selection_chooses_on_selection_and_scores_on_test():
    from preciocentral.application.backtest import heldout_selection

    rows = []
    # lightgbm wins on the selection window (origins 0-2), loses on the test window (3-5)
    for o in range(6):
        for model, err in (("naive", 10.0), ("lightgbm", 5.0 if o < 3 else 20.0)):
            rows.append(dict(model=model, product="A", origin=o, horizon=1, actual=100.0,
                             p10=90.0, p50=100.0 + err, p90=120.0))
    bt = pd.DataFrame(rows)
    sel = heldout_selection(bt, selection_origins=[0, 1, 2], test_origins=[3, 4, 5])
    r = sel.loc["A"]
    assert r["model"] == "lightgbm"
    assert r["selection_mae"] == pytest.approx(5.0)
    assert r["mae"] == pytest.approx(20.0)          # honest: scored on held-out
    assert r["baseline_mae"] == pytest.approx(10.0)
    assert r["improvement_pct"] == pytest.approx(-100.0)
