import numpy as np
import pandas as pd
import pytest

from preciocentral.adapters.models import LightGBMQuantile, Naive, SeasonalNaive, truncate_panel


def _panel(n=260, products=("A", "B"), seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-06", periods=n, freq="7D")
    panel = {}
    for k, p in enumerate(products):
        season = 0.1 * np.sin(2 * np.pi * np.arange(n) / 52)
        mean = (1000 + 500 * k) * np.exp(season + np.cumsum(rng.normal(0, 0.03, n)))
        panel[p] = pd.DataFrame({"date": dates, "mean": mean, "min": mean * 0.9, "max": mean * 1.1})
    return panel


def test_truncate_panel_drops_future():
    panel = _panel()
    origin = panel["A"]["date"].iloc[100]
    t = truncate_panel(panel, origin)
    assert all(df["date"].max() == origin for df in t.values())


def test_naive_p50_is_last_value_and_quantiles_ordered():
    panel = _panel()
    origin = panel["A"]["date"].iloc[200]
    out = Naive().forecast(truncate_panel(panel, origin), origin, [1, 2])
    last = panel["A"].set_index("date").loc[origin, "mean"]
    row = out[(out["product"] == "A") & (out["horizon"] == 2)].iloc[0]
    assert row["p50"] == pytest.approx(last, rel=0.05)
    assert row["p10"] <= row["p50"] <= row["p90"]


def test_seasonal_naive_uses_value_52_weeks_before_target():
    panel = _panel()
    origin = panel["A"]["date"].iloc[200]
    out = SeasonalNaive().forecast(truncate_panel(panel, origin), origin, [1])
    expected = panel["A"]["mean"].iloc[201 - 52]
    assert out[out["product"] == "A"]["p50"].iloc[0] == pytest.approx(expected)


def test_lightgbm_forecasts_all_products_and_horizons():
    panel = _panel()
    origin = panel["A"]["date"].iloc[220]
    m = LightGBMQuantile(n_estimators=40)
    out = m.forecast(truncate_panel(panel, origin), origin, [1, 4])
    assert len(out) == 4
    assert (out["p10"] <= out["p50"]).all() and (out["p50"] <= out["p90"]).all()
    assert m.last_shap is not None and set(m.last_shap["product"]) == {"A", "B"}
