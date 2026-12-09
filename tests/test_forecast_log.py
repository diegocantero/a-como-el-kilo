import pandas as pd

from preciocentral.application.forecast_log import append_forecasts, score


def _fc(origin="2026-11-28", p50=1100.0, model="naive"):
    o = pd.Timestamp(origin)
    rows = []
    for h in (1, 2):
        rows.append(dict(product="Papa capira", horizon=h, p10=900.0, p50=p50, p90=1300.0, model=model,
                         selected=True, latest_price=1000.0, origin=o, target_date=o + pd.Timedelta(weeks=h)))
        rows.append({**rows[-1], "model": "other", "selected": False})
    return pd.DataFrame(rows)


def test_append_keeps_only_selected_model(tmp_path):
    log = append_forecasts(tmp_path / "log.csv", _fc(), run_date="2026-12-08")
    assert len(log) == 2
    assert set(log["model"]) == {"naive"}
    assert (tmp_path / "log.csv").exists()


def test_rerun_same_origin_does_not_overwrite_first_forecast(tmp_path):
    f = tmp_path / "log.csv"
    append_forecasts(f, _fc(p50=1100.0), run_date="2026-12-08")
    log = append_forecasts(f, _fc(p50=9999.0), run_date="2026-12-09")
    assert len(log) == 2
    assert (log["p50"] == 1100.0).all()
    assert (log["run_date"] == "2026-12-08").all()


def test_new_origin_is_appended(tmp_path):
    f = tmp_path / "log.csv"
    append_forecasts(f, _fc("2026-11-28"), run_date="2026-12-08")
    log = append_forecasts(f, _fc("2026-12-05"), run_date="2026-12-15")
    assert len(log) == 4


def test_score_joins_actual_price_and_flags_range(tmp_path):
    log = append_forecasts(tmp_path / "log.csv", _fc(), run_date="2026-12-08")
    prices = pd.DataFrame({"date": [pd.Timestamp("2026-12-05")], "product": ["Papa capira"], "mean": [1000.0]})
    s = score(log, prices)
    done = s[s["actual"].notna()]
    assert len(done) == 1
    r = done.iloc[0]
    assert r["error_pct"] == 10.0
    assert bool(r["in_range"]) is True
    assert s["actual"].isna().sum() == 1
