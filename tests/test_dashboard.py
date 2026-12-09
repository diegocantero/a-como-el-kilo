import pandas as pd

from preciocentral.interfaces.dashboard import chart, overview_table


def _fc():
    rows = []
    for h in (1, 2, 3, 4):
        rows.append(dict(product="Papa capira", horizon=h, p10=900.0, p50=1100.0, p90=1300.0,
                         model="naive", selected=True, latest_price=1000.0,
                         origin=pd.Timestamp("2026-11-28"),
                         target_date=pd.Timestamp("2026-11-28") + pd.Timedelta(weeks=h),
                         explanation="x"))
        rows.append({**rows[-1], "model": "lightgbm", "selected": False, "p50": 5.0})
    return pd.DataFrame(rows)


def test_overview_uses_selected_model_and_percent_change():
    t = overview_table(_fc())
    assert len(t) == 1
    assert t.loc[0, "Semana próxima"] == "$1.100"
    assert t.loc[0, "Cambio semana próxima"] == "+10.0%"
    assert t.loc[0, "Sugerencia"] == "Comprar antes"


def test_chart_has_history_and_forecast_band():
    prices = pd.DataFrame({"date": pd.date_range("2026-01-03", periods=48, freq="7D"),
                           "product": "Papa capira", "mean": 1000.0, "min": 900.0, "max": 1100.0})
    fig = chart(prices, _fc(), "Papa capira", 1)
    names = [t.name for t in fig.data]
    assert "Precio esperado" in names and "Precio promedio semanal" in names


def test_heldout_summary_pivots_mape_and_coverage():
    from preciocentral.interfaces.dashboard import heldout_summary

    bt = pd.DataFrame({"model": ["naive", "naive", "lightgbm_supply", "lightgbm_supply"],
                       "product": "A", "horizon": [1, 4, 1, 4], "mape": [5.0, 10.0, 4.0, 9.0],
                       "coverage_p10_p90": [0.8, 0.7, 0.9, 0.75]})
    t = heldout_summary(bt).set_index("Modelo")
    assert t.loc["Aprendizaje automático + abastecimiento", "Error promedio a 4 sem. (%)"] == 9.0
    assert t.loc["Repetir el último precio", "Acierto del rango a 1 sem. (%)"] == 80


def test_history_view_shows_pending_and_scored(tmp_path):
    from preciocentral.application.forecast_log import append_forecasts
    from preciocentral.interfaces.dashboard import history_view

    f = tmp_path / "log.csv"
    append_forecasts(f, _fc(), run_date="2026-12-08")
    prices = pd.DataFrame({"date": [pd.Timestamp("2026-12-05")], "product": ["Papa capira"], "mean": [1000.0]})
    md, t = history_view(prices, f)
    assert "1 predicciones ya se pueden comparar" in md
    assert (t["Precio real"] == "pendiente").sum() == 3
