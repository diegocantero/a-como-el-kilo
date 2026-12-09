import pandas as pd

from preciocentral.interfaces.static_site import build_site


def _inputs(tmp_path):
    o = pd.Timestamp("2026-11-28")
    fc = pd.DataFrame([dict(product="Papa capira", horizon=h, p10=900.0, p50=1100.0, p90=1300.0, model="naive",
                            selected=True, latest_price=1000.0, origin=o, target_date=o + pd.Timedelta(weeks=h),
                            explanation="x") for h in (1, 2, 3, 4)])
    prices = pd.DataFrame({"date": pd.date_range("2024-01-06", periods=150, freq="7D"), "product": "Papa capira",
                           "min": 900.0, "max": 1100.0, "mean": 1000.0})
    drv = pd.DataFrame({"product": ["Papa capira"], "feature": ["ret_1"], "shap": [0.01], "value": [0.02]})
    return fc, prices, drv


def test_build_site_writes_page_and_data(tmp_path):
    fc, prices, drv = _inputs(tmp_path)
    out = build_site(tmp_path / "site", fc, prices, drv, log_path=tmp_path / "none.csv")
    assert (out / "index.html").exists()
    f = pd.read_csv(out / "data" / "forecasts.csv")
    assert {"product", "horizon", "p10", "p50", "p90", "action", "label", "why"} <= set(f.columns)
    assert f.loc[0, "label"] == "Comprar antes"
    assert "empuja el precio" in f.loc[0, "why"]
    h = pd.read_csv(out / "data" / "history.csv")
    assert len(h) == 104  # last two years only
    assert (out / "data" / "log.csv").exists()
