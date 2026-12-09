import numpy as np
import pandas as pd

from preciocentral.application.features import build_design, regularize_weekly


def _series(n=200, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-06", periods=n, freq="7D")
    mean = 1000 * np.exp(np.cumsum(rng.normal(0, 0.05, n)))
    return pd.DataFrame({"date": dates, "mean": mean, "min": mean * 0.9, "max": mean * 1.1})


def test_regularize_keeps_gaps_as_nan_not_interpolated():
    s = _series(20).drop(index=[5, 6])
    reg = regularize_weekly(s)
    assert len(reg) == 20
    assert reg["mean"].isna().sum() == 2


def test_target_is_log_return_h_weeks_ahead():
    s = _series(120)
    X, y, meta = build_design(s, horizon=2)
    i = meta.index[60]
    origin = meta.loc[i, "date"]
    m = s.set_index("date")["mean"]
    expected = np.log(m[origin + pd.Timedelta(weeks=2)] / m[origin])
    assert np.isclose(y.loc[i], expected)


def test_no_leakage_features_ignore_future_values():
    """Features at origin t must be identical whatever happens after t."""
    s = _series(200)
    X1, _, meta1 = build_design(s, horizon=1, exog=None)
    cut = s["date"].iloc[150]
    s2 = s.copy()
    s2.loc[s2["date"] > cut, ["mean", "min", "max"]] *= 5.0  # change the future
    X2, _, meta2 = build_design(s2, horizon=1, exog=None)
    rows1 = X1[meta1["date"] <= cut]
    rows2 = X2[meta2["date"] <= cut]
    pd.testing.assert_frame_equal(rows1, rows2)


def test_exogenous_features_are_lagged():
    s = _series(120)
    exog = pd.DataFrame({"rain": np.arange(120, dtype=float)}, index=s["date"])
    X, _, meta = build_design(s, horizon=1, exog=exog, exog_lags=(2,))
    i = meta.index[50]
    origin = meta.loc[i, "date"]
    # rain_lag2 at origin must equal the value two weeks before the origin
    assert X.loc[i, "rain_lag2"] == exog.loc[origin - pd.Timedelta(weeks=2), "rain"]


def test_supply_features_enter_design_at_origin_without_extra_shift():
    s = _series(120)
    sup = pd.DataFrame({"sup_chg_prev": np.arange(120, dtype=float)}, index=s["date"])
    X, _, meta = build_design(s, horizon=1, supply=sup)
    i = meta.index[50]
    # supply frames are already publication-aligned: the value at the origin week is used as-is
    assert X.loc[i, "sup_chg_prev"] == sup.loc[meta.loc[i, "date"], "sup_chg_prev"]
